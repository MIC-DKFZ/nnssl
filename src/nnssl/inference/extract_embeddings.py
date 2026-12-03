"""Frozen nnFoundation embeddings: one feature vector per image, e.g. for linear probing or kNN.

Feature sets (--features):
  cnn          nnFoundationCNN, outputs of encoder stages 2, 3 and 4 (64, 128, 256 channels), averaged within each
               of the 8 octants of the input (3,584 dims)
  vit          nnFoundationViT, mean and standard deviation over all tokens of encoder blocks 32, 36 and 40
               (the last one after the final norm), each block L2-normalised (6,336 dims)
  vit_decoder  vit + the output of the second MAE decoder block, averaged within the 8 octants and L2-normalised
               (14,784 dims)

Preprocessing: the image is used at its own spacing (resample beforehand if needed), z-scored and centre cropped /
zero padded to the 192^3 input of the models. With --resize the whole image is instead resized to 192^3. Use
--no-normalize for images that are already normalised (e.g. z-scored on the full scan before cropping a region).

usage:
  nnssl_extract_embeddings -i images/ -o embeddings.npz --features vit
  nnssl_extract_embeddings -i a.nii.gz b.nii.gz -o embeddings.npz --features cnn -c nnFoundationCNN/checkpoint_final.pth
"""
import argparse
import os
from glob import glob

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F

from nnssl.architectures.architecture_registry import get_res_enc_l
from nnssl.architectures.evaMAE_module import EvaMAE

SIZE = 192
CNN_STAGES = (1, 2, 3)  # 0-based: stages 2, 3 and 4
VIT_BLOCKS = (32, 36, 40)
DECODER_BLOCKS = 2
HF_URL = "https://huggingface.co/MIC-DKFZ/{}/resolve/main/checkpoint_final.pth"


def default_checkpoint(model_name: str) -> str:
    from nnssl.model_sharing.model_download import download_file

    path = os.path.join(os.path.expanduser("~/.cache/nnfoundation"), model_name, "checkpoint_final.pth")
    if not os.path.isfile(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        download_file(HF_URL.format(model_name), path + ".part")
        os.replace(path + ".part", path)
    return path


def load_cnn(checkpoint: str) -> torch.nn.Module:
    network = get_res_enc_l(1, 1)
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["network_weights"])
    return network.encoder


def load_vit(checkpoint: str) -> EvaMAE:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    kwargs = dict(ckpt["nnssl_adaptation_plan"]["architecture_plans"]["arch_kwargs"])
    kwargs.update(patch_drop_rate=0.0, drop_path_rate=0.0, attn_drop_rate=0.0)
    network = EvaMAE(**kwargs)
    network.load_state_dict(ckpt["network_weights"])
    return network


def l2(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm().clamp(min=1e-12)


def octant_means(fmap: torch.Tensor) -> torch.Tensor:
    """[C, D, H, W] -> [8 * C]"""
    return F.adaptive_avg_pool3d(fmap.float(), 2).flatten(1).T.flatten()


@torch.inference_mode()
def embed_cnn(encoder, img: torch.Tensor) -> torch.Tensor:
    x = encoder.stem(img)
    feats = []
    for s, stage in enumerate(encoder.stages[: max(CNN_STAGES) + 1]):
        x = stage(x)
        if s in CNN_STAGES:
            feats.append(octant_means(x[0]))
    return torch.cat(feats)


@torch.inference_mode()
def embed_vit(network: EvaMAE, img: torch.Tensor, with_decoder: bool) -> torch.Tensor:
    x = network.down_projection(img)
    grid = x.shape[2:]
    x, rope, _ = network.eva._pos_embed(x.flatten(2).transpose(1, 2))
    depth = len(network.eva.blocks)
    feats = []
    for i, block in enumerate(network.eva.blocks, 1):
        x = block(x, rope=rope)
        if i in VIT_BLOCKS:
            t = (network.eva.norm(x) if i == depth else x)[0].float()
            feats.append(l2(torch.cat([t.mean(0), t.std(0)])))
    if with_decoder:
        y, rope, _ = network.decoder._pos_embed(network.eva.norm(x))
        for block in network.decoder.blocks[:DECODER_BLOCKS]:
            y = block(y, rope=rope)
        feats.append(l2(octant_means(y[0].T.reshape(-1, *grid))))
    return torch.cat(feats)


def load_image(path: str, resize: bool, normalize: bool = True) -> torch.Tensor:
    """-> [1, 1, 192, 192, 192] float tensor, z-scored unless normalize=False"""
    x = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(path)).astype(np.float32))[None, None]
    if resize:
        x = F.interpolate(x, size=(SIZE,) * 3, mode="trilinear", align_corners=False)
    if normalize:
        x = (x - x.mean()) / x.std().clamp(min=1e-8)
    if not resize:  # centre crop / zero pad to 192^3
        pad = []
        for n in reversed(x.shape[2:]):
            lo = (SIZE - n) // 2
            pad += [lo, SIZE - n - lo]
        x = F.pad(x, pad)
    return x


def main():
    parser = argparse.ArgumentParser(description="Frozen nnFoundation embeddings, one vector per image.")
    parser.add_argument("-i", "--input", nargs="+", required=True, help="image files or folders of .nii.gz images")
    parser.add_argument("-o", "--output", required=True, help="output .npz with the arrays names and features")
    parser.add_argument("--features", choices=("cnn", "vit", "vit_decoder"), default="vit")
    parser.add_argument("-c", "--checkpoint", default=None,
                        help="checkpoint_final.pth; downloaded from Hugging Face if not given")
    parser.add_argument("--resize", action="store_true",
                        help="resize the whole image to 192^3 instead of centre cropping / padding it")
    parser.add_argument("--no-normalize", action="store_true",
                        help="skip the z-scoring, for images that are already normalised (e.g. z-scored on the "
                             "full scan before cropping a region of interest)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    files = []
    for p in args.input:
        files += sorted(glob(os.path.join(p, "*.nii.gz"))) if os.path.isdir(p) else [p]
    assert files, "no input images found"
    names = [os.path.basename(f).removesuffix(".gz").removesuffix(".nii") for f in files]
    if len(set(names)) < len(names):  # e.g. <case>/image.nii.gz: fall back to the full paths
        names = [os.path.abspath(f) for f in files]

    model_name = "nnFoundationCNN" if args.features == "cnn" else "nnFoundationViT"
    checkpoint = args.checkpoint or default_checkpoint(model_name)
    device = torch.device(args.device)
    if args.features == "cnn":
        network = load_cnn(checkpoint)
        embed = embed_cnn
    else:
        network = load_vit(checkpoint)
        embed = lambda net, img: embed_vit(net, img, with_decoder=args.features == "vit_decoder")
    network.eval().to(device)
    amp = args.features != "cnn" and device.type == "cuda" and torch.cuda.is_bf16_supported()

    feats = []
    for j, path in enumerate(files):
        img = load_image(path, args.resize, normalize=not args.no_normalize).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            feats.append(embed(network, img).float().cpu().numpy())
        print(f"[{j + 1}/{len(files)}] {names[j]}", flush=True)
    feats = np.stack(feats)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez(args.output, names=np.array(names), features=feats)
    print(f"wrote {feats.shape[0]} x {feats.shape[1]} ({args.features}) -> {args.output}")


if __name__ == "__main__":
    main()

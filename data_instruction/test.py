# save as: extract_vfeat.py
import torch
from omegaconf import OmegaConf
from hydra.utils import instantiate

def load_visual_extractor_from_cfg(cfg_path: str, ckpt_path: str, device="cuda"):
    """
    1) 用 cfg 里的 model.params.vfeat_extractor instantiate 出视觉特征提取器
    2) 从 ckpt 里过滤出能匹配 vfeat_extractor.state_dict() 的权重并加载
    """
    cfg = OmegaConf.load(cfg_path)

    # repo 的 cfg 一般是 model.params.vfeat_extractor
    vfeat = instantiate(cfg.model.params.vfeat_extractor)
    vfeat.to(device).eval()

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)  # 兼容 {"state_dict": ...} 或直接 dict

    # ✅ 关键：自动过滤 keys —— 只保留“能匹配 vfeat_extractor 参数名”的部分
    tgt = vfeat.state_dict()
    filtered = {}

    # 尝试多种常见前缀剥离方式（因为 ckpt 可能来自 Lightning/DDP 等）
    # 目标：让 key 变成和 vfeat.state_dict() 一样的命名
    def strip_prefix(k: str, prefix: str):
        return k[len(prefix):] if k.startswith(prefix) else k

    for k, v in state.items():
        k2 = k
        for p in ["model.", "module.", "net."]:
            k2 = strip_prefix(k2, p)

        # 常见情况：ckpt 里会是 "vfeat_extractor.xxx" 或 "afeat_extractor.xxx"
        # 我们只要 vfeat 的那部分
        if k2.startswith("vfeat_extractor."):
            k3 = k2[len("vfeat_extractor."):]
        else:
            # 有些 ckpt 直接就是 open_clip 的结构（AVCLIP），那就让后面的“匹配检测”来决定
            k3 = k2

        # 只有当参数名、shape 都对得上，才加载
        if k3 in tgt and tgt[k3].shape == v.shape:
            filtered[k3] = v

    missing, unexpected = vfeat.load_state_dict(filtered, strict=False)
    print(f"[vfeat] loaded keys: {len(filtered)}")
    print(f"[vfeat] missing: {len(missing)}, unexpected: {len(unexpected)}")

    return vfeat

@torch.no_grad()
def main():
    cfg_path = "./pretrained/cfg-23-12-22T16-13-38.yaml"
    ckpt_path = "./scratch/u5ge/yuncy.u5ge/checkpoints/synchformer_state_dict.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vfeat = load_visual_extractor_from_cfg(cfg_path, ckpt_path, device=device)

    # =========================
    # 输入张量 shape 的注意点：
    # 这里“先用假数据跑通”，确认 vfeat forward 返回 shape
    # 真正用时你必须复用 repo 的视频预处理（采样/resize/归一化/维度顺序）
    # =========================

    # 常见两种：
    # 1) [B, C, T, H, W]
    x = torch.randn(1, 3, 16, 224, 224, device=device)

    try:
        out = vfeat(x)
        print("forward OK, out shape =", tuple(out.shape))
        return
    except Exception as e1:
        print("Failed with [B,C,T,H,W], err =", repr(e1))

    # 2) [B, T, C, H, W]
    x = torch.randn(1, 16, 3, 224, 224, device=device)
    out = vfeat(x)
    print("forward OK, out shape =", tuple(out.shape))

if __name__ == "__main__":
    main()
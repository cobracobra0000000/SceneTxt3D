from pathlib import Path

def collect_color_frames(root_dir: Path):
    # print(f"🔍 Root 目录：{root_dir}")
    all_frames = []
    for ai_folder in root_dir.iterdir():
        if not (ai_folder.is_dir() and ai_folder.name.startswith("ai_")):
            continue
        images_dir = ai_folder / "images"
        if not images_dir.is_dir():
            print(f"   ⚠️ {ai_folder.name} 下沒有 images/ 資料夾")
            continue
        # 找 previews
        preview_dirs = list(images_dir.glob("scene_cam_*_geometry_preview"))
        if not preview_dirs:
            print(f"   ⚠️ {ai_folder.name}/images/ 下找不到 scene_cam_*_geometry_preview")
            continue

        for preview in preview_dirs:
            frames = list(preview.glob("frame.*.color.jpg"))
            # print(f"   🖼 {ai_folder.name}/images/{preview.name} 找到 {len(frames)} 張 .color.jpg")
            all_frames.extend(frames)

    return all_frames

if __name__ == "__main__":
    root = Path("/media/avlab/8TB/Hypersim_de")
    if not root.is_dir():
        raise RuntimeError(f"{root} 不是一个有效目录！")

    frames = collect_color_frames(root)
    frames.sort()
    for p in frames:
        print("  ", p)
    print(f"\n✅ 总共抓到 {len(frames)} 张 frame_*.color.jpg")

    from PIL import Image
    geo = frames[-1].as_posix()
    geo = geo.replace("color.jpg", "normal_bump_cam.png")
    print("geo pth: ", geo)
    img = Image.open(geo)

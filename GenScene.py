import cv2, os, csv, json
import numpy as np
from typing import Tuple
import random, math
from pathlib import Path
from utils import rgb_2_spherical
from PIL import Image
from tqdm import tqdm
from utils.spherical_2_rgb import spherical2RGB
from utils.OpenGL_function import rotate_image, GLImageRotator
from utils.InternVL import ini_Model, Gen_Caption
from utils.get_pic_pth import collect_color_frames
from Gen2 import create_text_images, replace_white_with_color

def random_hsv_color(v_fixed=200):
    # OpenCV HSV 範圍：H ∈ [0,179], S ∈ [0,255], V ∈ [0,255]
    h = random.randint(0, 179)
    s = random.randint(0, 255)
    v = v_fixed
    return (h, s, v)

import cv2
import numpy as np

def calculate_average_brightness_in_rect(image_path, rect_pts):
    """
    Calculate the average brightness of an image only within a specified quadrilateral.

    Args:
        image_path (str): Path to the image file.
        rect_pts (np.ndarray): Array of shape (4,2) specifying the corners of the rect (x,y).

    Returns:
        avg_brightness (float): Average V-channel value inside the polygon (0-255).
        area (float): Contour area of the polygon in pixels.
    """
    # 1. 讀圖並轉 HSV
    img = cv2.imread(image_path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]

    # 2. 計算多邊形面積
    area = cv2.contourArea(rect_pts.astype(np.float32))

    # 3. 建立遮罩
    mask = np.zeros_like(v_channel, dtype=np.uint8)
    # rect_pts 需是整數
    pts = rect_pts.astype(np.int32)[None, :, :]
    cv2.fillPoly(mask, pts, 255)

    # 4. 只取遮罩範圍內的 V 通道值
    v_masked = v_channel[mask == 255]

    # 5. 計算平均亮度
    if v_masked.size == 0:
        avg_brightness = 0.0
    else:
        avg_brightness = float(np.mean(v_masked))

    return avg_brightness

def calculate_average_brightness(image_path):
    """
    Calculate the average brightness of an image.
    
    Args:
        image_path (str): Path to the image file
    
    Returns:
        float: Average brightness of the image (0-255)
    """
    # Read the image
    img = cv2.imread(image_path)
    
    # 將 BGR 圖片轉換為 HSV 色彩空間
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 取得 V (Value) 通道
    v_channel = hsv[:, :, 2]

    # 計算 V 通道的平均值
    avg_brightness = np.mean(v_channel)
    
    return avg_brightness

def find_max_inscribed_rect_and_center_rgb(
    img: np.ndarray,
    angle_step: float = 1.0
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """
    返回：
      best_pts: numpy.ndarray (4×2) 浮点型，矩形四角坐标 [x, y]
      center_rgb: (R, G, B) 中心点的像素值
    """
    # 1. 最大同灰度连通区域
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask_region, gray_val, _ = find_largest_same_gray_conn_comp(gray)
    mask0 = mask_region.astype(np.uint8)

    # 2. 多角度取样找最大内切矩形
    h, w = mask0.shape
    center = (w / 2.0, h / 2.0)
    best_area = 0
    best_pts = None

    for angle in np.arange(0, 1, angle_step):
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        mask_r = cv2.warpAffine(mask0, M, (w, h),
                                flags=cv2.INTER_NEAREST,
                                borderValue=0)
        x, y, rw, rh = largest_axis_aligned_rect(mask_r)
        area_rect = rw * rh
        if area_rect <= best_area:
            continue

        # 逆旋转顶点回原图
        rect = np.array([[x, y, 1],
                         [x+rw, y, 1],
                         [x+rw, y+rh, 1],
                         [x, y+rh, 1]]).T  # 3×4
        M_inv = cv2.getRotationMatrix2D(center, -angle, 1.0)
        orig = M_inv.dot(rect)  # 2×4
        best_area = area_rect
        best_pts = orig.T       # 4×2

    if best_pts is None:
        raise RuntimeError("在区域内找不到内切矩形")

    pts32 = best_pts.astype(np.float32)

    # 1) 调用 minAreaRect，拿到真正的几何中心
    (center, (w_rect, h_rect), angle) = cv2.minAreaRect(pts32)
    cx, cy = center

    # 2) 四舍五入并裁剪到图像范围
    ix = int(round(cx))
    iy = int(round(cy))
    ix = max(0, min(ix, img.shape[1] - 1))
    iy = max(0, min(iy, img.shape[0] - 1))

    # 3) 读取该点的 BGR，再转成 (R,G,B)
    b, g, r = img[iy, ix]
    center_bgr = (b, g, r)


    return best_pts, center_bgr

def overlay_no_alpha(bg, fg, target):
    """
    將 fg 圖（BGR, 沒有 alpha）直接貼到 bg 圖上，
    使 fg 的中心對齊 bg 上的 target(x,y)，不做旋轉。
    """
    # 1. 確保 fg、bg 都是 BGR（三通道）
    if fg.ndim == 2:
        fg = cv2.cvtColor(fg, cv2.COLOR_GRAY2BGR)
    if bg.ndim == 2:
        bg = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)

    th, tw = fg.shape[:2]
    tx, ty = target

    # 2. 計算貼圖 ROI 在背景上的座標
    x1 = int(tx - tw/2)
    y1 = int(ty - th/2)
    x2 = x1 + tw
    y2 = y1 + th
    h_bg, w_bg = bg.shape[:2]

    # 裁剪到背景邊界內
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w_bg, x2), min(h_bg, y2)
    if x1c >= x2c or y1c >= y2c:
        # 完全不在背景範圍內
        return bg

    # 對應到 fg 上的區域
    rx1, ry1 = x1c - x1, y1c - y1
    rx2, ry2 = rx1 + (x2c - x1c), ry1 + (y2c - y1c)

    roi_bg = bg[y1c:y2c, x1c:x2c]
    roi_fg = fg[ry1:ry2, rx1:rx2]

    # 3. 由前景 BGR 轉灰階、二值化成單通道 mask
    gray = cv2.cvtColor(roi_fg, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)

    # 4. 複製前景到背景
    cv2.copyTo(roi_fg, mask, roi_bg)

    # 5. 把疊合後的區塊放回原圖
    bg[y1c:y2c, x1c:x2c] = roi_bg
    return bg

def overlay_with_alpha(bg, fg, target, alpha=0.5):
    """
    將 fg 圖（BGR, 沒有 alpha）疊加到 bg 圖上，
    中心對齊到 bg 的 target(x,y)，並在 fg 的非黑（>30）區域使用 alpha 透明度混合。

    參數：
      bg: np.ndarray, 背景圖 (H×W×3) BGR
      fg: np.ndarray, 前景圖 (h×w×3) BGR
      target: tuple(int x, int y)，貼圖中心在背景上的座標
      alpha: float [0.0,1.0]，前景圖的不透明度

    回傳：
      np.ndarray, 同 bg 大小，貼合後的結果圖
    """
    # 1. 確保都是 3 通道 BGR
    if fg.ndim == 2:
        fg = cv2.cvtColor(fg, cv2.COLOR_GRAY2BGR)
    if bg.ndim == 2:
        bg = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)

    th, tw = fg.shape[:2]
    tx, ty = target

    # 2. 計算在 bg 上的 ROI 範圍
    x1 = int(tx - tw/2)
    y1 = int(ty - th/2)
    x2, y2 = x1 + tw, y1 + th
    h_bg, w_bg = bg.shape[:2]

    # 裁剪到背景邊界
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w_bg, x2), min(h_bg, y2)
    if x1c >= x2c or y1c >= y2c:
        return bg

    # 對應到 fg 的區域
    rx1, ry1 = x1c - x1, y1c - y1
    rx2, ry2 = rx1 + (x2c - x1c), ry1 + (y2c - y1c)

    # 3. 擷取 ROI
    roi_bg = bg[y1c:y2c, x1c:x2c].astype(np.float32)
    roi_fg = fg[ry1:ry2, rx1:rx2].astype(np.float32)

    # 4. 產生文字遮罩：前景非黑色視為文字區域
    gray = cv2.cvtColor(roi_fg.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
    mask = mask.astype(bool)[..., None]  # shape (h', w', 1)

    # 5. 計算混合結果
    mixed = roi_fg * alpha + roi_bg * (1 - alpha)  # shape (h', w', 3)

    # 6. 用 np.where 進行逐像素選擇
    blended = np.where(mask, mixed, roi_bg)

    # 7. 寫回並轉回 uint8
    bg[y1c:y2c, x1c:x2c] = blended.astype(np.uint8)
    return bg

def rect_properties_rel_to_y_axis(
    pts: np.ndarray
) -> Tuple[Tuple[float, float], Tuple[float, float], float, float]:
    """
    给定一个 N×2 数组 pts（矩形顶点），计算：
      - 矩形中心 (cx, cy)
      - 矩形长宽 (w, h) —— w 一定是较长边
      - angle_x: 相对于水平 x 轴 的旋转角度，逆时针为正 (°)
      - angle_y: 相对于垂直 y 轴 的旋转角度，逆时针为正 (°)

    返回：( (cx, cy), (w, h), angle_x, angle_y )
    """
    # 1. 转为 float32 并调用 minAreaRect
    pts32 = pts.astype(np.float32)
    (cx, cy), (w, h), angle_x = cv2.minAreaRect(pts32)

    # 2. 保证 w 是“长边”，h 是“短边”
    if w < h:
        w, h = h, w
        angle_x += 90

    # 3. 规范 angle_x 到 [-90,  90)
    angle_x = (angle_x + 180) % 180  # 先到 [0,180)
    if angle_x >= 90:
        angle_x -= 180                 # 再到 [-90,90)

    # 4. 计算相对于 y 轴的角度 angle_y
    #    方法：angle_y = angle_x + 90，然后规范到 [-90,90)
    angle_y = (angle_x + 90) % 180
    if angle_y >= 90:
        angle_y -= 180

    return (cx, cy), (w, h), angle_x, angle_y

def get_rad(theta, phi, gamma):
    return (np.deg2rad(theta), np.deg2rad(phi), np.deg2rad(gamma))

def compute_common_bbox(img1, threshold=150):
    """
    計算兩張圖片中白色文字的共同邊界 (top, bottom, left, right)
    參數:
      img1, img2: 輸入影像，必須為灰階或單通道影像
      threshold: 判定白色的閾值 (預設200，可依需要調整)
    回傳:
      (top, bottom, left, right) 四個邊界座標，或 None 表示跳過
    """
    try:
        # 若影像為彩色，先轉換為灰階
        if len(img1.shape) > 2:
            img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)

        # 找出兩張影像中像素值大於 threshold 的座標
        # np.where 回傳 (rows, cols)
        coords1 = np.where(img1 >= threshold)

        # 檢查是否有找到任何白色像素
        if coords1[0].size == 0:
            print("Skipping image: Not enough white text area")
            return None

        # 分別計算每張影像的邊界 (注意：第一個維度為 row, 即 y；第二個為 col, 即 x)
        top1, bottom1 = np.min(coords1[0]), np.max(coords1[0])
        left1, right1 = np.min(coords1[1]), np.max(coords1[1])
        return top1, bottom1, left1, right1

    except Exception as e:
        print(f"Error in compute_common_bbox: {e}")
        return None

# 範例：使用計算出的邊界來裁切兩張圖片
def crop_images_to_common_bbox(img1, top, bottom, left, right):
    cropped1 = img1[top:bottom+1, left:right+1]
    return cropped1


# Calculate and print average brightness of the source image
if __name__ == "__main__":
    root = Path("/media/ee303/N/Hypersim_de")
    data_root = Path("/media/ee303/2T/Syn3DTxt_scene_easy")
    if not root.is_dir():
        raise RuntimeError(f"{root} 不是一个有效目录！")
    frames = collect_color_frames(root)
    frames.sort()
    data_img_pth = os.path.join(data_root, "images")
    data_bboxs_pth = os.path.join(data_root, "Bboxs")
    data_normal_mask_pth = os.path.join(data_root, "normal_mask")
    data_normal_pth = os.path.join(data_root, "normals")
    data_mask_pth = os.path.join(data_root, "masks")
    data_meta_pth = os.path.join(data_root, "metadatas")
    ttf_list = os.listdir("fonts/ttf")
    # read csv for text need to be rendered
    csv_path = "short_texts.csv"
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        # txt_list = [row[0] for row in reader]
        txt_list = [row[0] for i, row in enumerate(reader) if (i+1) % 2 == 0]
    
    # init caption vlm
    model, tokenizer, generation_config = ini_Model()
    rotator = GLImageRotator(width=800, height=600)
    for idx, frame in tqdm(enumerate(frames),
                       total=len(frames),
                       desc="Processing frames"):
        # if idx<37349:
        #     print("skipping ",idx) 
        #     continue
        src_pth = frame.as_posix()

        normal_img = cv2.imread(normal_path)
        normal_path = src_pth.replace("color.jpg", "normal_bump_cam.png")
        normal_pth = os.path.join(data_normal_pth, str(idx)+".png")
        cv2.imwrite(normal_pth, normal_img)


        src_pth = src_pth.replace("geometry", "final")
        src_pth = src_pth.replace("color", "tonemap")
        src_img = cv2.imread(src_pth)

        #------------------------------------------------------
        # get rec box and color(normal bgr)
        #------------------------------------------------------
        rect_pts, mean_bgr = find_max_inscribed_rect_and_center_rgb(normal_img, angle_step=2)
        area = cv2.contourArea(rect_pts.astype(np.float32))
        if area < 150 * 150:
            # 太小，忽略這一筆
            continue

        #------------------------------------------------------
        # get img brightness so the color of the render text better fit the env
        #------------------------------------------------------
        # brightness = calculate_average_brightness(src_pth)
        brightness = calculate_average_brightness_in_rect(src_pth, rect_pts)
        #------------------------------------------------------
        # get rec parameters
        #------------------------------------------------------
        input_h, input_w, _ = normal_img.shape
        (center_scene, (w_scene, h_scene), angle_scene, angle_x) = rect_properties_rel_to_y_axis(rect_pts)
        h_scene = int(h_scene)
        w_scene = int(w_scene)
        center_ratio = [center_scene[0]/input_w, center_scene[1]/input_h]

        #------------------------------------------------------
        # calculate 3d rotatated angle
        #------------------------------------------------------
        bgr = np.array(mean_bgr,dtype=float)
        # print('scene bgr', bgr)
        th,ph = rgb_2_spherical.RGB2spherical(bgr, 'bgr')
        # print('scene angel', th, ph)
        angles = {"theta":th,"phi":ph}

        #------------------------------------------------------
        # Save Bbox image
        #------------------------------------------------------
        out = src_img.copy()
        cv2.polylines(out, [rect_pts.reshape(-1,1,2).astype(np.int32)],
                    True, (0,255,0), 2)
        bbox_pth = os.path.join(data_bboxs_pth, str(idx)+".png")
        cv2.imwrite(bbox_pth, out)

        #------------------------------------------------------
        # Gen first Txt-mask
        #------------------------------------------------------
        text_idx = idx%len(txt_list)
        ttf_idx = idx%len(ttf_list)
        mask_s = create_text_images([txt_list[text_idx]],ttf_list[ttf_idx])  # kai
        mask_s_bytes = mask_s[0].make_blob(format='PNG')
        nparr_s = np.frombuffer(mask_s_bytes, np.uint8)
        mask_s_cv = cv2.imdecode(nparr_s, cv2.IMREAD_COLOR)
        # _, mask_s_cv = cv2.threshold(mask_s_cv, 128, 255, cv2.THRESH_BINARY) # pure binary mask if open kinda ugly
        # cv2.imwrite("check_org_mask.png", mask_s_cv)

        #------------------------------------------------------
        # 3D rotation using OPENGL
        #------------------------------------------------------
        pil_image = Image.fromarray(cv2.cvtColor(mask_s_cv, cv2.COLOR_BGR2RGB))
        if abs(angle_scene)==90:
            angle_scene = -angle_scene
        else: angle_scene=0
        # result = rotate_image(pil_image, angles['theta'], angles['phi'], angle_scene, center_position=center_ratio)
        result = rotator.render(pil_image, angles['theta'], angles['phi'], angle_scene, center_position=center_ratio)
        # result.save("check_3D_rotated_mask.png")
        #----------------------- compute middle_line angle for alignment ------------------------------
        # tl, tr, bl, br = compute_black_rect_corners(result, bg_gray=0.1, approx_eps=0.02)
        # lm_x = (tl[0] + bl[0]) / 2.0
        # lm_y = (tl[1] + bl[1]) / 2.0
        # rm_x = (tr[0] + br[0]) / 2.0
        # rm_y = (tr[1] + br[1]) / 2.0
        # dx = rm_x - lm_x
        # dy = -(rm_y - lm_y)
        # angle_ = math.degrees(math.atan2(dy, dx))
        # delta_a = (-angle_scene) - angle_
        # print("gamma before: ", angle_, "delta: ", delta_a, "target angle:")
        # result = rotate_image(pil_image, angles['theta'], angles['phi'], delta_a)
        # tl, tr, bl, br = compute_black_rect_corners(result, bg_gray=0.1, approx_eps=0.02)
        # lm_x = (tl[0] + bl[0]) / 2.0
        # lm_y = (tl[1] + bl[1]) / 2.0
        # rm_x = (tr[0] + br[0]) / 2.0
        # rm_y = (tr[1] + br[1]) / 2.0
        # dx = rm_x - lm_x
        # dy = -(rm_y - lm_y)
        # angle_ = math.degrees(math.atan2(dy, dx))
        # result.save("after_correction.png")
        # print("gamma now: ", angle_)
        
        #------------------------------------------------------
        # Crop Image to eliminate the OpenGL background
        #------------------------------------------------------
        result_cv = cv2.cvtColor(np.asarray(result), cv2.COLOR_RGB2BGR)
        box_prm = compute_common_bbox(result_cv)
        if box_prm is None:continue
        top, bottom, left, right = box_prm
        
        result_cv = crop_images_to_common_bbox(result_cv, top, bottom, left, right)
        # cv2.imwrite("after_cropped.png", result_cv)

        #------------------------------------------------------
        # get org mask size (old_w,old_h) & scene area size
        # Scale down mask to fit mask
        #------------------------------------------------------
        old_h, old_w, _ = result_cv.shape
        ratio_w = w_scene/old_w
        ratio_h = h_scene/old_h
        if (ratio_w < ratio_h):
            new_h = int(old_h*ratio_w)
            new_w = w_scene
        elif (ratio_h <= ratio_w ):
            new_w = int(old_w*ratio_h)
            new_h = h_scene

        new_w, new_h = int(new_w), int(new_h)
        if new_w * new_h <= 0: continue
        result_cv = cv2.resize(result_cv, (new_w, new_h))
        # print("old (w,h): ",(old_w,old_h), " scene (w,h): ", (w_scene, h_scene), " new (w,h): ", (new_w,new_h))
        mask_pth = os.path.join(data_mask_pth, str(idx)+".png")
        cv2.imwrite(mask_pth, result_cv) # final binary mask
        r_mask_normal = result_cv.copy()

        #------------------------------------------------------
        # generate color mask according to binary-mask
        #------------------------------------------------------
        hsv = random_hsv_color(v_fixed=brightness)
        _, bgr = spherical2RGB(theta=angles.get("theta", 0), phi=angles.get("phi", 0))
        hsv_np = np.uint8([[list(hsv)]])      # shape=(1,1,3)
        real_bgr = cv2.cvtColor(hsv_np, cv2.COLOR_HSV2BGR)[0,0]
        r_real_mask = replace_white_with_color(result_cv,real_bgr)

        #------------------------------------------------------
        # reder color mask to scene
        #------------------------------------------------------
        result = overlay_with_alpha(src_img, r_real_mask, target=center_scene, alpha=0.6)
        result_PIL = Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        # model, tokenizer, generation_config = ini_Model()
        response = Gen_Caption(model, tokenizer, generation_config, txt_list[text_idx], img=result_PIL)
        # print(f"Response: {response}")
        img_pth = os.path.join(data_img_pth, str(idx)+".png")
        cv2.imwrite(img_pth, result)

        #------------------------------------------------------
        # surface normal RGB mask
        #------------------------------------------------------
        normal_mask_pth = os.path.join(data_normal_mask_pth, str(idx)+".png")
        r_3d_mask = replace_white_with_color(r_mask_normal, bgr)
        cv2.imwrite(normal_mask_pth,r_3d_mask)
        
        #------------------------------------------------------
        # json file for caption and redered text
        #------------------------------------------------------
        metadata = {'text':txt_list[text_idx], 
                    'font':ttf_list[ttf_idx],
                    '[theta, phi]':angles,
                    'hypersim_pth':src_pth,
                    'bbox':rect_pts.tolist(),
                    'caption':response
                    }
        json_pth = os.path.join(data_meta_pth, str(idx)+'.json')
        with open(json_pth, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=4)
            
    rotator.cleanup()

import cv2
import numpy as np
from typing import Tuple, List

def has_hole(mask: np.ndarray) -> bool:
    """
    检测二值掩码 mask 中是否存在“hole”（内部独立的背景岛）。
    返回 True 如果有 hole，否则 False。
    """
    # 转成 0/255 uint8
    m8 = (mask.astype(np.uint8)) * 255
    # 使用 CCOMP 获取轮廓及其层级关系
    contours, hierarchy = cv2.findContours(
        m8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return False
    # OpenCV 的 hierarchy 形状可能是 (1, N, 4) 或 (N, 1, 4)
    hier = hierarchy[0] if hierarchy.ndim == 3 else hierarchy
    # 层级数组里 [Next, Prev, First_Child, Parent]
    # 任何一个 Parent != -1 就说明有 hole
    return any(h[3] != -1 for h in hier)

def find_largest_same_gray_conn_comp(
    normal_gray: np.ndarray,
    depth_gray: np.ndarray = None,
    debug_info: dict = None
) -> Tuple[np.ndarray, int, int]:
    """
    先查找 normal_gray 中的连通区域[Kai] \
    在单通道灰度图 gray 中，找出“同灰度且连通”的区域中面积最大的一块。
    只保留面积最大的 3 个连通块，并基于 has_hole 检测逻辑，从中
    选出第一个不带 hole 的；如果前三大都有 hole，就退回最大的那块。
    返回：
      mask:    bool 数组, 最大区域的掩码
      gray_val: int,       该区域的灰度值
      area:    int,        区域像素数
    """
    if depth_gray is None:
        unique_vals = np.unique(normal_gray)
        # 
        top_regions = []    # 最多存 3 个条目：{'area','gray_val','mask'}
        min_area = float('inf')

        # 遍历每个灰度值
        for val in unique_vals:
            bin_mask = (normal_gray == val).astype(np.uint8)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                bin_mask, connectivity=8)

            # 遍历该灰度值下的每个连通块
            for lbl in range(1, num_labels):
                area = int(stats[lbl, cv2.CC_STAT_AREA])

                # 若 top_regions 少于 3 个，直接加入
                if len(top_regions) < 3:
                    mask = (labels == lbl)
                    top_regions.append({'area': area, 'gray_val': int(val), 'mask': mask})
                    if len(top_regions) == 3:
                        min_area = min(r['area'] for r in top_regions)
                    continue

                # 若已满 3 个，只有面积更大的才替换最小的
                if area > min_area:
                    mask = (labels == lbl)
                    # 找到当前最小区域的索引并替换
                    smallest_idx = min(range(3), key=lambda i: top_regions[i]['area'])
                    top_regions[smallest_idx] = {'area': area, 'gray_val': int(val), 'mask': mask}
                    min_area = min(r['area'] for r in top_regions)

        if not top_regions:
            raise RuntimeError("找不到任何连通块")

        # 根据面积降序排序，优先考虑最大的
        top_regions.sort(key=lambda r: r['area'], reverse=True)
        regions = []
        # 在前三大里找第一个不带 hole 的
        for reg in top_regions:
            if not has_hole(reg['mask']):
                regions.append({'mask': reg['mask'], 'gray_val': reg['gray_val'], 'area': reg['area']})


        # 回傳前兩個
        if len(regions) < 2:
            for i in range(len(regions)):
                regions.append({'mask': np.zeros_like(regions[0]['mask']), 'gray_val': 0, 'area': 0})
        return regions[:2]
    
    else:
        all_regions = []
        # 新的處理邏輯：有depth_gray時
        unique_vals = np.unique(normal_gray)
        # 2. 去除黑色區域（避免找到黑色的normal）
        unique_vals = unique_vals[unique_vals > 15]

        for val in unique_vals:
            bin_mask = (normal_gray == val).astype(np.uint8)

            # morph close 容忍細線
            kernel_size = 3
            kernel = np.ones((kernel_size, kernel_size), np.uint8)
            bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel)

            # 3. 使用connectedComponentsWithStats找連通區域
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                bin_mask, connectivity=8)

            if debug_info and debug_info.get('verbose'):
                print(f"[DEBUG] Gray value {val}: {num_labels-1} connected components found.")

            for lbl in range(1, num_labels):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                if area < 50:
                    continue
                region_mask = (labels == lbl)

                # 4. 檢查該區域在depth_gray上的深度落差
                depth_vals = depth_gray[region_mask]
                if depth_vals.size == 0:
                    continue
                    
                # 計算深度值的標準差作為落差指標
                depth_std = np.std(depth_vals)
                
                if debug_info and debug_info.get('verbose'):
                    print(f"[DEBUG] Region {lbl} (gray={val}): area={region_mask.sum()}, depth_std={depth_std:.2f}")
                
                # 如果深度標準差過大，認為存在重疊面，跳過該區域
                depth_diff_th = 60  # 可調整的閾值
                if depth_std > depth_diff_th:
                    if debug_info and debug_info.get('verbose'):
                        print(f"[DEBUG] Skipping region {lbl} due to high depth variance (std={depth_std:.2f})")
                    continue

                # 5. 檢查該區域是否有洞，沒有洞就加入結果
                if not has_hole(region_mask):
                    all_regions.append({
                        'mask': region_mask, 
                        'gray_val': int(val), 
                        'area': int(region_mask.sum())
                    })

        # 最後全區域排序，回傳前兩大
        all_regions.sort(key=lambda r: r['area'], reverse=True)
        
        if debug_info and debug_info.get('verbose'):
            print(f"[DEBUG] Found {len(all_regions)} valid regions after depth filtering")
            for i, reg in enumerate(all_regions[:5]):  # 只打印前5個
                print(f"[DEBUG] Region {i}: area={reg['area']}, gray_val={reg['gray_val']}")
        
        if len(all_regions) < 2:
            for i in range(2 - len(all_regions)):
                all_regions.append({'mask': np.zeros_like(normal_gray, dtype=bool), 'gray_val': 0, 'area': 0})
        
        return all_regions[:2]

    """
    # 在 single‐channel gray 圖像中，找出「同灰度且連通」的區域中面積最大者，
    # 但只對像素數最多的 top_k 個 gray values 做 connectedComponentsWithStats，
    # 其餘直接跳過。其餘邏輯不變。
    # 回傳:
    #   mask:    bool array, 最大區域的掩碼
    #   gray_val: int,      這個區域的灰度值
    #   area:    int,       區域面積
    """
    """
    # # 先算出每個灰階值總共出現多少 pixel
    # vals, counts = np.unique(gray, return_counts=True)
    # # 按 counts 排序，取前 top_k 個灰階值
    # order = np.argsort(counts)[::-1]
    # top_vals = vals[order][:top_k]

    # top_regions = []  # 最多存 3 個：{'area','gray_val','mask'}
    # for val in top_vals:
    #     # 二值化
    #     bin_mask = (gray == val).astype(np.uint8)
    #     # 只要這個灰階根本沒出現就跳過
    #     if bin_mask.max() == 0:
    #         continue

    #     n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(
    #         bin_mask, connectivity=8)

    #     for lbl in range(1, n_lbl):
    #         area = int(stats[lbl, cv2.CC_STAT_AREA])
    #         mask = (labels == lbl)
    #         top_regions.append({
    #             'area': area,
    #             'gray_val': int(val),
    #             'mask': mask
    #         })

    # if not top_regions:
    #     raise RuntimeError("找不到任何連通塊")

    # # 只取面積最大的 3 筆（防萬一有超過 top_k * 多個 components）
    # top_regions.sort(key=lambda r: r['area'], reverse=True)
    # top_regions = top_regions[:top_k]

    # regions = []
    # for reg in top_regions:
    #     if not has_hole(reg['mask']):
    #         regions.append({'mask': reg['mask'], 'gray_val': reg['gray_val'], 'area': reg['area']})

    #     # 回傳前兩個
    # if len(regions) < 2:
    #     for i in range(len(regions)):
    #         regions.append({'mask': np.zeros_like(regions[0]['mask']), 'gray_val': 0, 'area': 0})
    # return regions[:2]
    """
    
def list_axis_aligned_rect(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    使用 NumPy 向量化版本，列出所有 axis-aligned 矩形（高度為 1），
    每一列視為 histogram，尋找最大的 rectangle（在每列上找最大矩形）。
    回傳格式：[(area, x, y, w, h)]，代表一個 (x, y, width, height)
    """
    rows, cols = mask.shape
    heights = np.zeros(cols, dtype=int)
    rects = []

    for i in range(rows):
        # 若 mask[i, j] 為 1，heights[j] += 1，否則設為 0
        heights = (heights + 1) * mask[i]

        stack = []
        for j in range(cols + 1):
            curr_h = heights[j] if j < cols else 0
            while stack and curr_h < heights[stack[-1]]:
                h = heights[stack.pop()]
                w = j if not stack else j - stack[-1] - 1
                x = stack[-1] + 1 if stack else 0
                rects.append((h * w, x, i - h + 1, w, h))
            stack.append(j)

    # 依照面積排序（可視需求保留 top N）
    rects.sort(key=lambda x: x[0], reverse=True)
    return rects

def list_axis_aligned_rect_slow(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    在二值掩码 mask(0/非0) 中，找到所有水平/垂直对齐的内切矩形，
    依照面積(大到小)排序，並去除重複，回傳 [(x, y, w, h), ...]
    """
    rows, cols = mask.shape
    heights = np.zeros(cols, dtype=int)
    rects = []
    for i in range(rows):
        for j in range(cols):
            heights[j] = heights[j] + 1 if mask[i, j] else 0
        stack = []
        for j in range(cols + 1):
            h0 = heights[j] if j < cols else 0
            while stack and h0 < heights[stack[-1]]:
                top = stack.pop()
                width = j if not stack else j - stack[-1] - 1
                area = heights[top] * width
                # rect: (x, y, w, h)
                x = stack[-1] + 1 if stack else 0
                y = i - heights[top] + 1
                w = width
                h = heights[top]
                rects.append((area, (x, y, w, h)))
            stack.append(j)
    # 依照面積排序，去除重複
    rects.sort(key=lambda x: x[0], reverse=True)
    seen = set()
    unique_rects = []
    for _, rect in rects:
        if rect not in seen:
            seen.add(rect)
            unique_rects.append(rect)
    return unique_rects

def largest_axis_aligned_rect(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """
    在二值掩码 mask(0/非0) 中，找到水平/垂直对齐的最大内切矩形。
    返回 (x, y, w, h)。
    """
    rows, cols = mask.shape
    heights = np.zeros(cols, dtype=int)
    max_area = 0
    best = (0, 0, 0, 0)
    for i in range(rows):
        for j in range(cols):
            heights[j] = heights[j] + 1 if mask[i, j] else 0
        stack = []
        for j in range(cols + 1):
            h0 = heights[j] if j < cols else 0
            while stack and h0 < heights[stack[-1]]:
                top = stack.pop()
                width = j if not stack else j - stack[-1] - 1
                area = heights[top] * width
                if area > max_area:
                    max_area = area
                    h1 = heights[top]
                    w1 = width
                    x1 = stack[-1] + 1 if stack else 0
                    y1 = i - h1 + 1
                    best = (x1, y1, w1, h1)
            stack.append(j)
    return best

def find_top2_inscribed_rect_and_center_rgb(
    normal_img: np.ndarray,
    depth_img: np.ndarray = None,
    debug_info: dict = None,
    angle_step: float = 1.0
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """
    返回：
      best_pts: numpy.ndarray (4×2) 浮点型，矩形四角坐标 [x, y]
      center_rgb: (R, G, B) 中心点的像素值
    """
    # 1. 最大同灰度连通区域
    normal_gray = cv2.cvtColor(normal_img, cv2.COLOR_BGR2GRAY)
    
    
    if depth_img is not None:
        # 如果有深度图，使用深度图的灰度值
        # blur_kernel = 5
        # normal_gray = cv2.GaussianBlur(normal_gray, (blur_kernel, blur_kernel), 0)
        depth_gray = cv2.cvtColor(depth_img, cv2.COLOR_BGR2GRAY)
        if debug_info:
            cv2.imwrite(f"{debug_info['debug_pth']}/depth_gray.png", depth_gray)     #save to depth img
            # cv2.imwrite(f"{debug_info['debug_pth']}/normal_gray_blurred.png", normal_gray)     #save to depth img

    else:
        depth_gray = None

    # 安全檢查 debug_info
    if debug_info is None:
        debug_info = {"check_inside": False, "debug_pth": "", "verbose": False}
    
    # 確保 verbose 鍵存在
    if 'verbose' not in debug_info:
        debug_info['verbose'] = False
        
    bbox_to_return = []
    # mask_region, gray_val, _ = find_largest_same_gray_conn_comp(gray)
    for region in find_largest_same_gray_conn_comp(normal_gray, depth_gray, debug_info=debug_info):
        mask_region = region['mask']
        gray_val = region['gray_val']
        area = region['area']
        mask0 = mask_region.astype(np.uint8)

        # 2. 多角度取样找最大内切矩形
        h, w = mask0.shape
        center = (w / 2.0, h / 2.0)

        mask_r = mask0
        x, y, rw, rh = largest_axis_aligned_rect(mask_r)
        area_rect = rw * rh

        rect_pts = np.array([[x, y],
                            [x+rw, y],
                            [x+rw, y+rh],
                            [x, y+rh]])  # 2 * 4

        rect_pts32 = rect_pts.astype(np.float32)

        # 1) 调用 minAreaRect，拿到真正的几何中心
        (center, (w_rect, h_rect), angle) = cv2.minAreaRect(rect_pts32)
        cx, cy = center

        # 2) 四舍五入并裁剪到图像范围
        ix = int(round(cx))
        iy = int(round(cy))
        ix = max(0, min(ix, normal_img.shape[1] - 1))
        iy = max(0, min(iy, normal_img.shape[0] - 1))

        # 3) 读取该点的 BGR，再转成 (R,G,B)
        b, g, r = normal_img[iy, ix]
        center_bgr = (b, g, r)

        # 排除黑色區域的 bbox（normal map 黑色通常是無效區域）
        if max(b, g, r) < 15:  # 或用其他閾值如 sum(center_bgr) < 30
            if debug_info:
                print(f"[DEBUG] Skipping bbox at black region: BGR={center_bgr} at ({ix}, {iy})")
            continue
         
        bbox_to_return.append((area, rect_pts, center_bgr, rw, rh))   # area, rect_pts, mean_bgr, w, h
        
    return bbox_to_return

def non_max_suppression(
    boxes: list[tuple[float, float, float, float]],
    scores: list[float],
    overlapThresh: float = 0.5,
    max_boxes: int = 2
) -> list[int]:
    """
    使用 Non-Maximum Suppression (NMS) 選出不重疊的前 max_boxes 個 boxes。
    
    參數:
      boxes: [(x1, y1, x2, y2), …]
      scores: 每個 box 的分數（例如面積）
      overlapThresh: IOU 閾值，超過則視為重疊
      max_boxes: 最多要取出的 box 數量
    
    回傳:
      pick: 選中的 boxes 在原 list 中的 indices
    """
    if len(boxes) == 0:
        return []

    # 轉成 numpy array，並確保為 float 型別
    boxes_arr = np.array(boxes, dtype=float)
    scores_arr = np.array(scores, dtype=float)

    x1 = boxes_arr[:, 0]
    y1 = boxes_arr[:, 1]
    x2 = boxes_arr[:, 2]
    y2 = boxes_arr[:, 3]

    # 計算每個 box 的面積
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    # 依 score 排序，從小到大
    idxs = np.argsort(scores_arr)

    pick = []
    while idxs.size > 0:
        # 取分數最大的那個 index
        last = idxs.size - 1
        i = idxs[last]
        pick.append(i)

        # 若已拿到足夠數量，就直接跳出
        if len(pick) >= max_boxes:
            break

        # 計算與其他所有 box 的重疊比例 (IOU)
        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])

        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / areas[idxs[:last]]

        # 刪除所有 IOU > overlapThresh 的 indices，以及已選中的 i
        remove_idxs = np.concatenate(
            ([last], np.where(iou > overlapThresh)[0])
        )
        idxs = np.delete(idxs, remove_idxs)

    return pick

def find_top_n_same_gray_conn_comp(
    gray: np.ndarray,
    num_regions: int = 1
) -> List[dict]:
    """
    找出num_regions个“同灰度且连通”的最大区域，
    不同灰度，面积从大到小排序返回。
    返回列表，元素为 {'area', 'gray_val', 'mask'}。
    """
    unique_vals = np.unique(gray)
    top_regions = []
    min_area = float('inf')

    for val in unique_vals:
        bin_mask = (gray == val).astype(np.uint8)
        # 形態學 closing，容忍細線雜訊，讓主體更完整 threshold for closing area
        kernel_size = 1
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            bin_mask, connectivity=8)

        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            mask = (labels == lbl)
            # 只保留最大num_regions个区域，灰度不同
            if len(top_regions) < num_regions:
                top_regions.append({'area': area, 'gray_val': int(val), 'mask': mask})
            else:
                # 找面积最小的区域索引
                min_idx = min(range(num_regions), key=lambda i: top_regions[i]['area'])
                if area > top_regions[min_idx]['area']:
                    top_regions[min_idx] = {'area': area, 'gray_val': int(val), 'mask': mask}
    # 排序
    top_regions.sort(key=lambda r: r['area'], reverse=True)
    # print(f"找到 {len(top_regions)} 个区域")  
    # print all the area of the regions
    # for i, reg in enumerate(top_regions):
    #     print(f"Region {i}: area={reg['area']}, gray_val={reg['gray_val']}")
    return top_regions


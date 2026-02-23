import os
import cv2
import torch
import numpy as np
import imageio.v2 as iio
from PIL import Image
from tqdm import tqdm
from scipy import stats
from einops import rearrange
from typing import Optional
from skimage.metrics import structural_similarity as SSIM, peak_signal_noise_ratio as psnr
from transformers import VideoMAEImageProcessor, VideoMAEForVideoClassification, ViTImageProcessor, ViTForImageClassification
import clip
import torch.nn.functional as F

device = torch.device("cuda:0")

# ---------------------- Shared Preprocessing ----------------------
def pad_to_12_frames(frames, target_length=12):
    current_len = len(frames)
    if current_len >= target_length:
        indices = [int(i * current_len / target_length) for i in range(target_length)]
        sampled_frames = [frames[i] for i in indices]
        return sampled_frames
    else:
        pad_indices = np.random.choice(current_len, size=target_length - current_len, replace=True)
        padding = [frames[i] for i in pad_indices]
        return np.concatenate([frames, padding], axis=0)

def pad_to_n_frames(frames_array, target_length=8):
    """
    Pads a NumPy array of frames to a target length by duplicating the last frame.
    If the array is longer, it will be truncated.
    """
    current_length = frames_array.shape[0]
    
    if current_length == target_length:
        return frames_array
    
    if current_length > target_length:
        return frames_array[:target_length]
    
    num_padding = target_length - current_length
    last_frame = frames_array[-1]
    padding = np.tile(last_frame, (num_padding, 1, 1, 1))
    
    return np.concatenate([frames_array, padding], axis=0)

def load_and_process_gif(path, target_size=(512, 512), num_frames=8):
    """
    Robustly loads a GIF, resizes each frame immediately, and then pads/truncates.
    """
    if not os.path.exists(path):
        print(f"Warning: File not found at {path}")
        return None
        
    try:
        resized_frames = []
        with iio.get_reader(path) as reader:
            for frame in reader:
                pil_image = Image.fromarray(frame)
                resized_image = pil_image.resize(target_size, Image.Resampling.LANCZOS)
                frame_np = np.array(resized_image)
                
                if frame_np.ndim == 2: # Grayscale
                    frame_np = np.stack([frame_np] * 3, axis=-1)
                elif frame_np.shape[2] == 4: # RGBA
                    frame_np = frame_np[..., :3]
                
                resized_frames.append(frame_np)
        
        if not resized_frames:
            return None
        
        video_array = np.stack(resized_frames, axis=0)
        processed_video = pad_to_n_frames(video_array, target_length=num_frames)
        
        return processed_video

    except Exception as e:
        print(f"Error processing file {path}: {e}")
        return None

def load_gif_videos(recon_root, target_root, num_samples, num_frames=8):
    recons_list, gt_list = [], [] 
    print("Loading, resizing, and padding GIF data...")
    for i in tqdm(range(num_samples)):
        recon_path = os.path.join(recon_root, f"{i}.gif")
        target_path = os.path.join(target_root, f"{i}.gif")

        recons_processed = load_and_process_gif(recon_path, num_frames=num_frames)
        gt_processed = load_and_process_gif(target_path, num_frames=num_frames)

        if recons_processed is not None and gt_processed is not None:
            recons_list.append(recons_processed)
            gt_list.append(gt_processed)
            
    if not recons_list or not gt_list:
        print("Warning: No valid data was loaded. Returning empty arrays.")
        return np.array([]), np.array([])
        
    return np.stack(recons_list), np.stack(gt_list)

def n_way_top_k_acc(pred, class_id, n_way, num_trials=40, top_k=1):
    if isinstance(class_id, int):
        class_id = [class_id]
    pick_range =[i for i in np.arange(len(pred)) if i not in class_id]
    corrects = 0
    for t in range(num_trials):
        idxs_picked = np.random.choice(pick_range, n_way-1, replace=False)
        for gt_id in class_id:
            pred_picked = torch.cat([pred[gt_id].unsqueeze(0), pred[idxs_picked]])
            pred_picked = pred_picked.argsort(descending=False)[-top_k:]
            if 0 in pred_picked:
                corrects += 1
                break
    return corrects / num_trials, np.sqrt(corrects / num_trials * (1 - corrects / num_trials) / num_trials)

@torch.no_grad()
def video_classify_metric(
        pred_videos: np.array,
        gt_videos: np.array,
        n_way: int = 50,
        num_trials: int = 100,
        top_k: int = 1,
        num_frames: int = 6,
        cache_dir: str = '.cache',
        device: Optional[str] = 'cuda',
        return_std: bool = False
):
    assert n_way > top_k
    processor = VideoMAEImageProcessor.from_pretrained('/home/yl/ssd_new/ymh/pretrain_weights/videomse', cache_dir=cache_dir)
    model = VideoMAEForVideoClassification.from_pretrained('/home/yl/ssd_new/ymh/pretrain_weights/videomse',
                                                           num_frames=num_frames,
                                                           cache_dir=cache_dir).to(device, torch.float16)
    model.eval()

    acc_list = []
    std_list = []

    for pred, gt in tqdm(zip(pred_videos, gt_videos)):
        pred = processor(list(pred), return_tensors='pt')
        gt = processor(list(gt), return_tensors='pt')
        gt_class_id = model(**gt.to(device, torch.float16)).logits.argsort(-1, descending=False).detach().flatten()[-3:]
        pred_out = model(**pred.to(device, torch.float16)).logits.softmax(-1).detach().flatten()

        acc, std = n_way_top_k_acc(pred_out, gt_class_id, n_way, num_trials, top_k)
        acc_list.append(acc)
        std_list.append(std)
    if return_std:
        return acc_list, std_list
    return acc_list

# ---------------------- Image Classification ----------------------

@torch.no_grad()
def img_classify_metric(
        pred_videos: np.array,
        gt_videos: np.array,
        n_way: int = 50,
        num_trials: int = 100,
        top_k: int = 1,
        cache_dir: str = '.cache',
        device: Optional[str] = 'cuda',
        return_std: bool = False
):
    assert n_way > top_k
    processor = ViTImageProcessor.from_pretrained('/home/yl/ssd_new/ymh/pretrain_weights/clip-base-16-224')
    model = ViTForImageClassification.from_pretrained('/home/yl/ssd_new/ymh/pretrain_weights/clip-base-16-224').to(device, torch.float16)
    model.eval()

    print('Model Loaded')

    acc_list = []
    std_list = []
    for pred, gt in tqdm(zip(pred_videos, gt_videos)):
        pred = processor(images=pred.astype(np.uint8), return_tensors='pt')
        gt = processor(images=gt.astype(np.uint8), return_tensors='pt')
        gt_class_id = model(**gt.to(device, torch.float16)).logits.argsort(-1, descending=False).detach().flatten()[-3:]
        pred_out = model(**pred.to(device, torch.float16)).logits.softmax(-1).detach().flatten()

        acc, std = n_way_top_k_acc(pred_out, gt_class_id, n_way, num_trials, top_k)
        acc_list.append(acc)
        std_list.append(std)
    if return_std:
        return acc_list, std_list
    return acc_list

# ---------------------- SSIM and PSNR ----------------------
def channel_last(img):
    if img.shape[-1] == 3:
        return img
    if len(img.shape) == 3:
        img = rearrange(img, 'c h w -> h w c')
    elif len(img.shape) == 4:
        img = rearrange(img, 'f c h w -> f h w c')
    else:
        raise ValueError(f'img shape should be 3 or 4, but got {len(img.shape)}')
    return img

def ssim_score_only(pred_videos, gt_videos, **kwargs):
    pred_videos = channel_last(pred_videos)
    gt_videos = channel_last(gt_videos)
    scores = []
    for pred, gt in zip(pred_videos, gt_videos):
        scores.append(ssim_metric(pred, gt))
    return np.mean(scores), np.std(scores)

def mse_metric(img1, img2):
    return F.mse_loss(torch.FloatTensor(img1/255.0), torch.FloatTensor(img2/255.0), reduction='mean').item()

def ssim_metric(img1, img2):
    return SSIM(img1, img2, data_range=255, channel_axis=-1)

def compute_psnr(recons_list, gt_list):
    scores = [np.mean([psnr(gt_list[i,j], recons_list[i,j], data_range=255.)
                      for j in range(gt_list.shape[1])]) for i in range(len(gt_list))]
    return np.mean(scores), np.std(scores)

# ---------------------- CLIP-PCC ----------------------

def cal_CLIP_pcc(predlist):
    device = torch.device("cuda:0")
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    pcc_list = []
    for i in range(predlist.shape[0]):
        cos_simlist = []
        pred_frames = predlist[i] 
        for j in range(pred_frames.shape[0]-1):
            img1 = Image.fromarray(np.uint8(pred_frames[j]))
            img2 = Image.fromarray(np.uint8(pred_frames[j+1]))

            recons1 = preprocess(img1).unsqueeze(0).to(device)
            recons2 = preprocess(img2).unsqueeze(0).to(device)

            with torch.no_grad():
                f1 = model.encode_image(recons1)
                f2 = model.encode_image(recons2)

            cos_sim = torch.cosine_similarity(f1, f2).cpu().item()
            cos_simlist.append(cos_sim)
        pcc_list.append(np.mean(cos_simlist))
    return pcc_list


# ---------------------- Hue Similarity ----------------------
def calculate_hue_similarity(img1, img2):
    img1_hsv = cv2.cvtColor(img1, cv2.COLOR_BGR2HSV)
    img2_hsv = cv2.cvtColor(img2, cv2.COLOR_BGR2HSV)

    img1_hue = img1_hsv[:, :, 0] / 360.0
    img2_hue = img2_hsv[:, :, 0] / 360.0

    similarity = np.sum(img1_hue * img2_hue) / (np.sqrt(np.sum(img1_hue ** 2)) * np.sqrt(np.sum(img2_hue ** 2)))
    return similarity

# ---------------------- Optical Flow ----------------------
def compute_epe(flow_gt, flow_pred):
    epe = np.linalg.norm(flow_gt - flow_pred, axis=-1)
    return epe


def compute_ae(flow_gt, flow_pred):
    dot_product = np.sum(flow_gt * flow_pred, axis=-1)
    norm_gt = np.linalg.norm(flow_gt, axis=-1)
    norm_pred = np.linalg.norm(flow_pred, axis=-1)
    cos_theta = dot_product / (norm_gt * norm_pred + 1e-8)
    ae = np.arccos(np.clip(cos_theta, -1.0, 1.0))
    ae = np.degrees(ae)
    return ae


def compute_optical_flow(frames):
    optical_flows = []
    for i in range(frames.shape[0] - 1):
        prev_frame = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        next_frame = cv2.cvtColor(frames[i + 1], cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev_frame, next_frame, None,
                                            0.5, 3, 15, 3, 5, 1.2, 0)
        optical_flows.append(flow)
    return optical_flows


def calculate_epe_ae(gt_ndarray, recons_ndarray):
    mean_epe_list = []
    mean_ae_list = []

    for i in tqdm(range(gt_ndarray.shape[0])):
        gif_frames = [frame for frame in recons_ndarray[i]]
        gt_resized = [frame for frame in gt_ndarray[i]]

        pred_flows = compute_optical_flow(np.array(gif_frames))
        gt_flows = compute_optical_flow(np.array(gt_resized))

        epe = compute_epe(np.array(gt_flows), np.array(pred_flows))
        ae = compute_ae(np.array(gt_flows), np.array(pred_flows))

        mean_epe_list.append(np.mean(epe))
        mean_ae_list.append(np.mean(ae))

    overall_mean_epe = np.mean(mean_epe_list)
    overall_mean_ae = np.mean(mean_ae_list)

    return mean_epe_list, overall_mean_ae

def calculate_epe_timecurve(gt_ndarray, recons_ndarray):
    N, T, H, W, C = gt_ndarray.shape
    curves_all = []

    for i in tqdm(range(N), desc="Compute EPE time-curves"):
        gif_frames = np.array(recons_ndarray[i])
        gt_frames  = np.array(gt_ndarray[i])

        pred_flows = compute_optical_flow(gif_frames) 
        gt_flows   = compute_optical_flow(gt_frames)

        epe_map = compute_epe(np.array(gt_flows), np.array(pred_flows))
        epe_t = epe_map.mean(axis=(1, 2))  
        curves_all.append(epe_t)

    curves_all = np.stack(curves_all, axis=0) 
    mean_curve = curves_all.mean(axis=0) 
    std_curve  = curves_all.std(axis=0)  

    return mean_curve, std_curve, curves_all

# ---------------------- Main ----------------------
log_buffer = []

def log_print(*args, **kwargs):
    text = " ".join(str(a) for a in args)
    print(text, **kwargs)
    log_buffer.append(text)

def main():
    for subj in [1]:
        recon_root = "/home/yl/ssd_new/ymh/SemVideo/result/subj1_Recon/video/WoMOTION"
        target_root = "/home/yl/ssd_new/ymh/SemVideo/result/target"
        num_samples = 1200

        log_print("Loading data...")
        recons_list, gt_list = load_gif_videos(recon_root, target_root, num_samples, num_frames=12)
        
        log_print("\n==> Image Classification")
        for n_way in [2,50]:
            mean, std = [], []
            for j in range(6):
                acc_list, std_list = img_classify_metric(
                    recons_list[:, j], gt_list[:, j],
                    n_way=n_way, top_k=1, num_trials=20,
                    return_std=True, device=device
                )
                mean.append(np.mean(acc_list))
                std.append(np.mean(std_list))
            log_print(f'{n_way}-Way img classification score: {np.mean(mean):.4f} ± {np.mean(std):.4f}')

        log_print("\n==> Hue Similarity")
        hue_scores = []
        for i in tqdm(range(num_samples)):
            corr = [
                calculate_hue_similarity(recons_list[i, j], gt_list[i, j])
                for j in range(6)
            ]
            hue_scores.append(np.mean(corr))
        log_print(f"Hue Similarity: {np.mean(hue_scores):.4f} ± {np.std(hue_scores):.4f}")

        log_print("\n==> Optical Flow")
        overall_epe, overall_ae = calculate_epe_ae(gt_list, recons_list)
        log_print(f"Overall Mean EPE: {np.mean(overall_epe):.4f}")
        log_print(f"Overall Mean AE : {np.mean(overall_ae):.4f}")

        log_print("\n==> SSIM")
        S = []
        for i in tqdm(range(num_samples)):
            ssim_frame = [
                SSIM(recons_list[i, j], gt_list[i, j], data_range=255, channel_axis=-1)
                for j in range(6)
            ]
            S.append(np.mean(ssim_frame))
        log_print(f"SSIM: {np.mean(S):.4f} ± {np.std(S):.4f}")

        log_print("\n==> PSNR")
        psnr_score, psnr_std = compute_psnr(recons_list, gt_list)
        log_print(f"PSNR: {psnr_score:.4f} ± {psnr_std:.4f}")
        
        acc_list, std_list = video_classify_metric(
            recons_list, gt_list,
            n_way=2, top_k=1, num_trials=20,
            num_frames=gt_list.shape[1],
            return_std=True, device=device
        )
        log_print(f'2-Way video classification score: {np.mean(acc_list):.4f} ± {np.mean(std_list):.4f}')
        acc_list, std_list = video_classify_metric(
            recons_list, gt_list,
            n_way=50, top_k=1, num_trials=20,
            num_frames=gt_list.shape[1],
            return_std=True, device=device
        )
        log_print(f'50-Way video classification score: {np.mean(acc_list):.4f} ± {np.mean(std_list):.4f}')

    log_print("\n================ Summary ================")
    for line in log_buffer:
        print(line)

if __name__ == '__main__':
    main()
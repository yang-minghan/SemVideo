import subprocess
from tqdm import tqdm
import torch
import os
import imageio
from einops import rearrange
import numpy as np
import cv2
import imageio.v3 as iio


def save_numpy_video_to_avi(numpy_video, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for i in tqdm(range(numpy_video.shape[0])):
        video_frames = numpy_video[i]  
        video_name = f"{i}.avi"
        output_path = os.path.join(output_folder, video_name)

        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        fps = 4  
        height, width, _ = video_frames[0].shape
        video_frames_uint8 = video_frames.astype(np.uint8)
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        for frame in video_frames_uint8:
            out.write(frame)

        out.release()


def convert_gif_to_avi(input_path, output_path):
    ffmpeg_cmd = [
        'ffmpeg',     
        '-i', input_path,  
        output_path    
    ]
    subprocess.run(ffmpeg_cmd)


def pad_to_12_frames(frames, target_length=8):
    current_len = len(frames)
    if current_len >= target_length:
        return frames[:target_length]  
    else:
        pad_indices = np.random.choice(current_len, size=target_length - current_len, replace=True)
        padding = [frames[i] for i in pad_indices]
        return np.concatenate([frames, padding], axis=0)


def safe_load_gif(gif_path, target_size=(512, 512)):
    frames = []
    try:
        for frame in iio.imiter(gif_path):
            if frame.ndim == 3 and frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2RGB)
            elif frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            
            frame_resized = cv2.resize(frame, target_size)
            frames.append(frame_resized)
            
        return np.array(frames) 
        
    except Exception as e:
        print(f"Error reading {gif_path}: {e}")
        return np.zeros((1, *target_size, 3), dtype=np.uint8)


def load_gif_videos(recon_root, target_root, num_samples):
    recons_list, gt_list = [], []
    
    for i in tqdm(range(0, num_samples)):
        recon_path = os.path.join(recon_root, f"{i}.gif")
        target_path = os.path.join(target_root, f"{i}.gif")

        recons = safe_load_gif(recon_path, target_size=(512, 512))
        gt = safe_load_gif(target_path, target_size=(512, 512))
        
        gt = pad_to_12_frames(gt, target_length=12)

        recons_list.append(recons)
        gt_list.append(gt)

    return np.stack(recons_list), np.stack(gt_list)


if __name__ == "__main__":
    for sub_ID in [1]:
        recon_root = f"/home/yl/ssd_new/ymh/SemVideo/result/subj1_Recon/video/WoMOTION"
        target_root = "/home/yl/ssd_new/ymh/SemVideo/result/target"
        num_samples = 1200

        recons_list, gt_list = load_gif_videos(recon_root, target_root, num_samples)

        if sub_ID == 100610:
            gt_path = '/home/yl/ssd_new/ymh/SemVideo/result/gt_avi_v4/'
            save_numpy_video_to_avi(gt_list, gt_path)

        recons_path = f'/home/yl/ssd_new/ymh/SemVideo/result/{sub_ID}_WoMOTION_avi_/'
        save_numpy_video_to_avi(recons_list, recons_path)
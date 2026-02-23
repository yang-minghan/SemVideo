import glob
import torch
import clip
from PIL import Image
import os
from einops import rearrange
import imageio
import cv2
import imageio.v3 as iio
from tqdm import tqdm
import numpy as np

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
device = torch.device('cuda:0')
model, preprocess = clip.load("ViT-B/32", device=device)

def cal_CLIP_pcc(predlist, VIFI_CLIP_list, bar):
    pcc_list = []
    for i in tqdm(range(predlist.shape[0])):
        if VIFI_CLIP_list[i] <= bar:
            pcc_list.append(0)
        else:
            cos_simlist = []
            pred_frames = predlist[i,:,:,:,:]
            for j in range(pred_frames.shape[0]-1):
                img_recons1 = Image.fromarray(np.uint8(pred_frames[j, :, :, :]))
                recons1 = preprocess(img_recons1).unsqueeze(0).to(device)
                recons1_features = model.encode_image(recons1)

                img_recons2 = Image.fromarray(np.uint8(pred_frames[j + 1, :, :, :]))
                recons2 = preprocess(img_recons2).unsqueeze(0).to(device)
                recons2_features = model.encode_image(recons2)

                cos_sim = torch.cosine_similarity(recons1_features, recons2_features).cpu().detach().numpy()
                cos_simlist.append(cos_sim)
            pcc_list.append(np.mean(cos_simlist))
    return pcc_list

recon_root = "/home/yl/ssd_new/ymh/SemVideo/result/subj1_Recon/video/WoHIGH"
num_samples = 1200
pred_list = []

for i in tqdm(range(num_samples)):
    gif_path = os.path.join(recon_root, f"{i}.gif")
    frames = iio.imread(gif_path, index=None)  
    frames_resized = np.array([cv2.resize(f, (512, 512)) for f in frames])
    pred_list.append(frames_resized)

pred_list = np.stack(pred_list)  
VIFI_CLIP_sub2 = np.load('/home/ymh/SemVideo/code/Evaluation_Metrics/ViFi_CLIP/vifi/sub1_WoHIGH_VIFICLIP.npy').flatten()

c = cal_CLIP_pcc(pred_list, VIFI_CLIP_sub2, 0.6)
print(np.mean(c))
print(np.std(c))
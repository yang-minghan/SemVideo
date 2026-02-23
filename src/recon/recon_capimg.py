from PIL import Image
import os
import PIL
import torch
import numpy as np
from tqdm import trange
from torch import autocast
from contextlib import nullcontext
from pytorch_lightning import seed_everything
from diffusers import StableDiffusionPipeline
from torchvision import transforms
seed_everything(42)
from PIL import Image
import re

def encode_image(image_path, vae, device):
    image = Image.open(image_path).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor()
    ])
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        z_tenc = vae.encode(image).latent_dist.sample()
        z_tenc = z_tenc * 0.18215 

    return z_tenc

def is_black_image(image_path):
    with Image.open(image_path) as img:
        # Convert image to grayscale
        gray_img = img.convert('L')
        # Check if all pixels are black (value 0)
        return not gray_img.getbbox()

def find_black_images(directory):
    black_images = []
    for filename in os.listdir(directory):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
            image_path = os.path.join(directory, filename)
            if is_black_image(image_path):
                # Extract numeric part from the filename
                match = re.search(r'(\d+)', filename)
                if match:
                    # Convert to int to remove leading zeros, then back to string
                    black_images.append(str(int(match.group(1))))
    return black_images


def load_img_from_arr(img_arr):
    image = Image.fromarray(img_arr).convert("RGB")
    w, h = 512, 512
    image = image.resize((w, h), resample=PIL.Image.LANCZOS)
    image = np.array(image).astype(np.float32) / 255.0
    image = image[None].transpose(0, 3, 1, 2)
    image = torch.from_numpy(image)
    return 2.*image - 1.

def main():
    gpu = 1
    all_decoded =  True
    black_decoded = False
    for subject in  [0,1,2]:
        for t_num in [75]:
            device = torch.device(f"cuda:{gpu}") if torch.cuda.is_available() else torch.device("cpu")
            model_id = "/home/yl/ssd_new/pretrain_weights/stable-diffusion-v1-4" 
            pipeline = StableDiffusionPipeline.from_pretrained(model_id).to(device)
            pipeline.to(device)  
            scale = 5.0
            n_iter = 1
            precision = 'autocast'
            precision_scope = autocast if precision == "autocast" else nullcontext
            outdir = f'/home/ymh/SemVideo/code/recon/img_cap'
            os.makedirs(outdir, exist_ok=True)
            sample_path = os.path.join(outdir, f"samples_{subject}/")
            os.makedirs(sample_path, exist_ok=True)
            target_path = f"/home/yl/ssd_new/ymh/SemVideo/result/subj{subject}_Recon/img_v4"
            os.makedirs(target_path, exist_ok=True)
            precision = 'autocast'
            t_enc = 28
            empty_prompt = [""]
            print(f"target t_enc is {t_enc} steps")
            label = np.load("/home/ymh/metric/label/our2coco.npy")
            if subject == 0:
                iddd = "WoMOTION"
            elif subject == 1:
                iddd = "WoHIGH"
            else:
                iddd = "WoLOW"
            scores_c = np.load(f'/home/ymh/SemVideo/IMGCAP/subj100610_{iddd}/1/1_pre_c.npy')
            if all_decoded:
                print("------------")
                for imgidx in range(0,1200):
                #for imgidx in ['15']:
                    carr = scores_c[int(imgidx),:].reshape(77,768)
                    c = torch.Tensor(carr).unsqueeze(0).to(device)
                    print(c.shape)
                    base_count = 0
                    with torch.no_grad():
                        with precision_scope("cuda"):
                            for n in trange(n_iter, desc="Sampling"):
                                timesteps = torch.tensor([0], dtype=torch.long, device=device) 
                                if 1==1:
                                    samples = pipeline(
                                        prompt_embeds=c,
                                        #latents=z_enc,
                                        guidance_scale=7.5,
                                        negative_prompt="low quality, bad quality, lowres, bad anatomy, bad hands, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry, deformed, poorly drawn face, deformed face, deformed hands, deformed fingers, deformed digits, deformed body,",
                                        num_inference_steps=t_enc
                                    ).images
                                    for i, sample in enumerate(samples):
                                        sample = sample.resize((512, 512))
                                        sample.save(os.path.join(f"/home/yl/ssd_new/ymh/SemVideo/result/subj1_Recon/frames/{iddd}", f"{int(imgidx)}.jpg"))
                                base_count += 1
            if black_decoded:
                black_img_list=find_black_images('/home/yl/ssd_new/ymh/SemVideo/result/subj1_Recon/frames/motion')
                print(black_img_list)
                

if __name__ == "__main__":
    main()
import h5py
from regex import F
from diffusers import StableDiffusionPipeline
import time
import os
from PIL import Image
import numpy as np
import torch


def create_pipe():
    model_id = "/home/yl/ssd_new/pretrain_weights/stable-diffusion-v1-4"  
    pipe = StableDiffusionPipeline.from_pretrained(model_id).to("cuda:1")
    return pipe


def embed2img(args, pipe, embeddings):
    # pipe = create_pipe(args.target_data)
    image = pipe(
        prompt_embeds=embeddings,
        negative_prompt="low quality, bad quality, lowres, bad anatomy, bad hands, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry, deformed, poorly drawn face, deformed face, deformed hands, deformed fingers, deformed digits, deformed body,",
        num_inference_steps=28,
        guidance_scale=7.0,
    ).images[0]
    return image

def caption2img(args, captions):
    pipe = create_pipe(args.target_data)
    image = pipe(
        prompt = captions,
        negative_prompt="low quality, bad quality, lowres, bad anatomy, bad hands, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry, deformed, poorly drawn face, deformed face, deformed hands, deformed fingers, deformed digits, deformed body,",
        num_inference_steps=28,
        guidance_scale=7.0,
    ).images[0]
    return image




if __name__ == '__main__':
    
    text_source = 'qwen2b_2runs_1cap_ext' # using qwen with 2 rounds prompt to generate 1 caption based coco caption 
    text_encoder = 'stable-diffusion-2-1_text_encoder'

    pipe = create_pipe(text_encoder)

    with h5py.File('/root/autodl-tmp/cvpr25_data/subj_target/subj01/qwen2b_2runs_1cap_ext_stable-diffusion-2-1_text_encoder.h5', 'r') as hf:
        subj = '01'
        for cocoid, prompt_embeds in zip(hf['cocoids'], hf['embeddings']):

            print(cocoid, prompt_embeds.shape)
            image = pipe(prompt_embeds=torch.from_numpy(prompt_embeds).unsqueeze(0), negative_prompt_embeds=None, num_inference_steps=50, guidance_scale=7.5).images[0]
            
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)

            ori_coco_img_path = os.path.join(f'/root/autodl-tmp/cvpr25_data/preprocessed_img/subj{subj}', f'{cocoid}.jpg')
            ori_coco_img = Image.open(ori_coco_img_path)
            if ori_coco_img.height != image.height:
                image = image.resize((image.width, ori_coco_img.height))
            
            combined_image = Image.new('RGB', (ori_coco_img.width + image.width, ori_coco_img.height))
            combined_image.paste(ori_coco_img, (0, 0))
            combined_image.paste(image, (ori_coco_img.width, 0))

            output_path = f'{cocoid}_combined.jpg'
            combined_image.save(output_path)
            


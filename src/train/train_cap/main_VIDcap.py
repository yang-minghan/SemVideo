import os
import logging
from utils import soft_clip_loss
import img_generation
import numpy as np
import torch
import torch.nn as nn
import time
import argparse
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel
from dataloaderv1 import get_dataloader
import models
from torchsummary import summary

def parse_argument():
    parser = argparse.ArgumentParser(description='fMRI to Latent Space Mapping Pipeline')

    parser.add_argument('--subjs', type=str, nargs='+', help='A list of subjects')

    parser.add_argument('--roi', type=str, default = 'nsdgeneral', help='ROI')

    parser.add_argument('--train_trial_type', type=str, default = 'all', help='using each trial or avgeral trial for train fmri')

    parser.add_argument('--test_trial_type', type=str, default = 'avg', help='using each trial or avgeral trial for train fmri')

    parser.add_argument('--source_data', type=str, default = 'fmri', help='fmri / shared_embed')

    parser.add_argument('--target_data', type=str, default = 'stable-diffusion-v1-4_text_encoder', help='stable-diffusion-v1-4_text_encoder, flux.1-dev_text_encoder_2, etc')
    
    parser.add_argument('--target_cap', type=str, default = 'qwen_fine_cap', help='qwen2b_2runs_1cap_ext/qwen_fine_cap / coco_cap')
    
    parser.add_argument('--target_type', type=str, default = 'ori', help='ori, mean, max')

    parser.add_argument('--model', type=str, default = 'mlp', help='mapping method: RidgeCV, linear, mlp')

    parser.add_argument('--coco_cls_model', type=str, default = 'no', help='using coco classification to assist learning')

    parser.add_argument('--subj_embed_model', type=str, default = 'finetune', help='finetune or fix subj embedding model')

    parser.add_argument('--diffusion_prior_model', type=str, default = 'yes', help='using diffusion prior to enhance learning effect')

    parser.add_argument('--weight_prior', type=float, default=2, help='lr for linear / mlp model')

    parser.add_argument('--weight_infonce', type=float, default=1, help='lr for linear / mlp model')

    parser.add_argument('--hidden_dim', type=int, nargs='+', default=4096, help='hidden dim for mlp model')

    parser.add_argument('--batch_size', type=int, default=128, help='batch size for dataloader')

    parser.add_argument('--lr', type=float, default=0.0001, help='lr for linear / mlp model')

    parser.add_argument('--epoch', type=int, default=100, help='epoch for linear / mlp model')

    parser.add_argument('--temp', type=float, default=0.07, help='temp for infonce loss')

    parser.add_argument('--alpha', type=int, nargs='+', default=[0.01], help='hyperparameters for RidgeCV')

    parser.add_argument('--preprocess', type=str, default = 'std', help='z-score data preprocess')

    parser.add_argument('--decode', action='store_true',default = True, help='decode img from latent')

    parser.add_argument('--decode_num', type=int, default=5, help='number of images to decode')
    
    parser.add_argument('--model_save_pth', type=str, default = '/root/autodl-tmp/codes/trained_model', help='')

    parser.add_argument('--img_save_pth', type=str, default = '/root/autodl-tmp/codes/img_save', help='')

    parser.add_argument('--data_dir', type=str, default = '/root/autodl-tmp/cvpr25_data/preprocessed_data', help='')

    parser.add_argument('--coco_num_classes', type=int, default=90, help='coco common object classes')

    parser.add_argument('--weight_coco_cls', type=float, default=0.05, help='lr for linear / mlp model')

    parser.add_argument('--MEM',action='store_true',default = False, help='memory')

    parser.add_argument('--TEST',action='store_true',default = False, help='test')

    args = parser.parse_args()

    return args

def load_model_and_processor(model_path: str):
    model = CLIPModel.from_pretrained(model_path)
    processor = CLIPProcessor.from_pretrained(model_path)
    return model, processor

def train(args, model, subj_model = None,mem_model=None, coco_classifier = None, DiffusionPrior=None,pipe=None,text_projection=None,img_model=None):
    trainable_params = []

    if args.coco_cls_model == 'yes':
        trainable_params.extend(coco_classifier.parameters())
    
    if args.subj_embed_model == 'finetune':
        trainable_params.extend(subj_model.parameters())

    if args.diffusion_prior_model == 'yes':
        trainable_params.extend(DiffusionPrior.parameters())

    trainable_params.extend(model.parameters())

    optimizer = torch.optim.Adam(trainable_params, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epoch)
    l2_loss = nn.MSELoss()
    coco_cls_loss = nn.BCEWithLogitsLoss()

    for epoch in range(args.epoch):
        train_loader = get_dataloader(args.batch_size,args.subj)
        
        since = time.time()
        model.train()
        if args.coco_cls_model == 'yes':
            coco_classifier.train()
        if args.subj_embed_model == 'finetune':
            subj_model.train()
        if args.diffusion_prior_model == 'yes':
            DiffusionPrior.train()

        for i, data in enumerate(train_loader):
            batch_loss = torch.tensor(0.0, device=args.device)
            source_data, target_data= data
            source_data = source_data[:,epoch%2,:]
            if i == 0:
                print(f'source_data shape: {source_data.shape}')
                print(f'target_data shape: {target_data.shape}')

            subj_shared_embed = subj_model(source_data.to(args.device), 0)
            target_data = target_data.to(args.device).float()
            subj_shared_embed = subj_shared_embed.view(-1, subj_shared_embed.shape[-1])
            target_data = target_data.view(-1, 77, 768)

            subj_shared_embed, target_data = mixco_data(subj_shared_embed, target_data.view(target_data.shape[0], -1),0.15)

            if args.MEM:
                subj_embed=torch.cat((subj_shared_embed,subj_mem_embed), dim=1)
            else:
                subj_embed=subj_shared_embed

            pred = model(subj_embed)

            if args.diffusion_prior_model == 'yes':
                denoising_loss, denoising_preds = DiffusionPrior(text_embed = pred.view(pred.shape[0], 77, -1), image_embed = target_data.view(target_data.shape[0], 77, -1))

            mse_loss = l2_loss(pred, target_data.view(target_data.shape[0], -1))

            batch_loss = batch_loss + mse_loss

            infonce_loss = soft_clip_loss(pred.view(target_data.shape[0], -1), target_data.view(target_data.shape[0], -1))

            batch_loss = batch_loss + args.weight_infonce * infonce_loss 
            if args.diffusion_prior_model == 'yes':
                batch_loss = batch_loss + args.weight_prior * denoising_loss

            optimizer.zero_grad()
            batch_loss.backward()
            optimizer.step()

            if i % 10 == 0:
                if args.diffusion_prior_model == 'yes':
                    print(f'epoch: {epoch}, step: {i}, total loss: {batch_loss.item():.6f}, mse loss: {mse_loss.item():.6f}, infonce loss: {(args.weight_infonce * infonce_loss).item():.6f}, prior loss: {(args.weight_prior * denoising_loss).item():.6f}')
                    logging.info(f'epoch: {epoch}, step: {i}, total loss: {batch_loss.item():.6f}, mse loss: {mse_loss.item():.6f}, infonce loss: {(args.weight_infonce * infonce_loss).item():.6f},prior loss: {(args.weight_prior * denoising_loss).item():.6f}')
                else:
                    print(f'epoch: {epoch}, step: {i}, total loss: {batch_loss.item():.6f}, mse loss: {mse_loss.item():.6f}, infonce loss: {(args.weight_infonce * infonce_loss).item():.6f}')
                    logging.info(f'epoch: {epoch}, step: {i}, total loss: {batch_loss.item():.6f}, mse loss: {mse_loss.item():.6f}, infonce loss: {(args.weight_infonce * infonce_loss).item():.6f}')
            

        scheduler.step()
 
        print(f'Epoch {epoch} completed in {(time.time() - since)//60}m, {(time.time() - since)%60}s')
        logging.info(f'Epoch {epoch} completed in {(time.time() - since)//60}m, {(time.time() - since)%60}s')

        if epoch % 10 == 0:
            del train_loader
            w_sdir=os.path.join(args.weights_savedir,f'model_checkpoint_epoch{epoch + 1}.pth')
            if 1==8 :
                torch.save(
                    {   
                        "prior_state_dict":DiffusionPrior.state_dict(),
                        "net_state_dict":model.state_dict(),
                        "model_state_dict":subj_model.state_dict(),
                        "mem_state_dict":mem_model.state_dict(),
                    },
                    w_sdir,
                )
            else:
                torch.save(
                    {    
                        "prior_state_dict":DiffusionPrior.state_dict(),
                        "net_state_dict":model.state_dict(),
                        "model_state_dict":subj_model.state_dict(),
                    },
                    w_sdir,
                )
            test_loader = get_dataloader(args.batch_size,args.subj,False)
            test(args, model, test_loader, subj_model = subj_model,mem_model=mem_model, epoch=epoch, DiffusionPrior=DiffusionPrior,pipe=pipe)
            train_loader = None
            del test_loader


    return [model, subj_model, DiffusionPrior]

def test(args, model, test_loader, subj_model=None, mem_model=None,epoch = None, DiffusionPrior=None,pipe=None,part = 1):
    print("-"*10)
    model.eval()

    if args.subj_embed_model == 'finetune':
        subj_model.eval()
    if args.diffusion_prior_model == 'yes':
        DiffusionPrior.eval()

    preds = []
    targets = []
    with torch.no_grad():
        for i, data in enumerate(test_loader):
            source_datass,target_datass = data
            subj_shared_embed = subj_model(source_datass.to(args.device), 0)
            target_data = target_datass.to(args.device).float()
            mlp_preds = model(subj_shared_embed)
            
            target_data = target_data.view(-1, 77, 768)

            if args.diffusion_prior_model == 'yes':
                denoising_loss, denoising_preds = DiffusionPrior(text_embed = mlp_preds.view(mlp_preds.shape[0], 77, -1), image_embed = mlp_preds.view(mlp_preds.shape[0], 77, -1))
                preds.append(denoising_preds)
            else:
                preds.append(mlp_preds)
            targets.append(target_data)

    preds = torch.cat(preds, dim=0)
    targets = torch.cat(targets, dim=0)
    os.makedirs(f'{args.savedir}/{part}', exist_ok=True)
    np.save(f'{args.savedir}/{part}/{part}_pre_c.npy', preds.cpu().numpy()) 

    err = torch.norm(preds.view(preds.shape[0], -1) - targets.view(targets.shape[0], -1), p=2) / len(preds)

    print('Mean L2 distance between predictions and targets is: ', err.item())
    logging.info('Mean L2 distance between predictions and targets is: %s', err.item())

    corr = torch_correlation_score(targets.view(targets.shape[0], -1), preds.view(preds.shape[0], -1))

    print('Correlation Score between predictions and targets is: ', corr.item())
    logging.info('Correlation Score between predictions and targets is: %s', corr.item())


    if args.decode:
        import img_generation
        sample_path1 = os.path.join(args.sample_path, f"epoch{epoch+1}")
        os.makedirs(sample_path1, exist_ok=True)

        for i in [1,5,10,15,20,25,30]:
            for num in range(0,2):
                pred_img = img_generation.embed2img(args, pipe, preds[i].view(1, 77, -1).to("cuda:1"))
                pred_img.save(os.path.join(sample_path1, f"{i:05}_{num:03}.png"))

        del preds
        del targets 
        


def mixco_data(source, target, alpha=0.15):
    assert source.shape[0] == target.shape[0] , "Source and target batch sizes do not match"
    B = source.size(0)

    shuffle_idx = torch.randperm(B, device=source.device)

    lam = np.random.beta(alpha, alpha)

    source_shuffled = source[shuffle_idx]
    target_shuffled = target[shuffle_idx]
    
    source_mix = lam * source + (1 - lam) * source_shuffled
    target_mix = lam * target + (1 - lam) * target_shuffled

    return source_mix, target_mix

def torch_correlation_score(targets, preds):
    targets_flat = targets.view(targets.size(0), -1)
    preds_flat = preds.view(preds.size(0), -1)
    
    combined = torch.cat((targets_flat, preds_flat), dim=0)
    
    corr_matrix = torch.corrcoef(combined)
    
    num_samples = targets_flat.size(0)
    corr_score = corr_matrix[:num_samples, num_samples:]
    
    avg_corr_score = torch.mean(corr_score)
    
    return avg_corr_score

def main(args):
    if args.source_data == 'shared_embed':
        in_dim = 4096
        args.save_name_source = 'shared'
    else:
        in_dim = 4096
        args.save_name_source = 'fmri'
    if args.target_data == 'stable-diffusion-2-1_text_encoder':
        out_dim = 1024*77
        args.save_name_target = 'sd21'
    if args.target_data == 'stable-diffusion-v1-4_text_encoder':
        out_dim = 768*77
        args.save_name_target = 'sd14'
    if args.MEM:
        model = models.img_brainMLP(input=8192)
    else:
         model = models.brainMLP(hidden_dim=4096)

    args.unique_model_name=f"subj{args.subj}_llava"

    args.weights_savedir=f"/home/yl/ssd_new/ymh/SemVideo/VIDCAP/{args.unique_model_name}/"
    os.makedirs(args.weights_savedir, exist_ok=True)
    args.savedir=f"/home/ymh/SemVideo/VIDCAP/{args.unique_model_name}"
    os.makedirs(args.savedir, exist_ok=True)
    args.outdir = f'/home/ymh/SemVideo/VIDCAP/decoded/{args.unique_model_name}/'
    os.makedirs(args.outdir, exist_ok=True)
    args.sample_path = os.path.join(args.outdir, f"sample")
    os.makedirs(args.sample_path, exist_ok=True)

    logging.basicConfig(filename=f'/home/ymh/SemVideo/VIDCAP/log/{args.unique_model_name}.log', level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    print(args)
    logging.info(args)
    args.device="cuda:0"
    summary(model.cuda(), (in_dim,))
    logging.info(summary(model.cuda(), (in_dim,)))

    subj_model = models.SubjRidgeRegression(input_sizes=[13447], out_features=4096).to(args.device)
    model = model.to(args.device)

    if 1==-1:
        checkpoint = torch.load('/home/yl/ssd_new/pretrain_weights/mindeye2/final_multisubject_subj07/last.pth', map_location='cpu')
        pretrained_state_dict = checkpoint['model_state_dict']
        for k, v in pretrained_state_dict.items():
            if 'ridge' in k:
                subj_model.state_dict()[k.replace('ridge.', '')] = v
                print('{} is loaded.'.format(k.replace('ridge.', '')))
        del checkpoint
    
    
    if args.MEM:
        mem_model = models.MemRidgeRegression(input_sizes=[15724,14278,13039,12682], out_features=512).to(args.device)
    else:
        mem_model=None
    if args.coco_cls_model == 'yes':
        coco_classifier = models.SubjEmbed2COCO(hidden_dim=args.hidden_dim, num_classes=args.coco_num_classes).to(args.device)
    else: 
        coco_classifier = None

    if args.diffusion_prior_model == 'yes':
        PriorNetwork = models.PriorNetwork(dim=out_dim//77, depth=4, dim_head=64, heads=8, causal=False, num_tokens=77)
    
        DiffusionPrior = models.BrainDiffusionPrior(net=PriorNetwork,
                                                        image_embed_dim=out_dim//77,
                                                        condition_on_text_encodings=False,
                                                        timesteps=1000,
                                                        cond_drop_prob=0)
        DiffusionPrior = DiffusionPrior.to(args.device)
    else:
        DiffusionPrior = None



    pipe = img_generation.create_pipe()

    if False:
        for subj in [1]:
            args.decode = False
            test_loader = get_dataloader(args.batch_size,args.subj,False)
            test(args, model, test_loader, subj_model = subj_model,mem_model=mem_model, epoch=1000, DiffusionPrior=DiffusionPrior,pipe=pipe)
    model = train(args, model, subj_model = subj_model,mem_model=mem_model, coco_classifier=coco_classifier, DiffusionPrior=DiffusionPrior,pipe=pipe)

if __name__=='__main__':
    for subj in [1]:
        args = parse_argument()
        args.subj = subj
        main(args)
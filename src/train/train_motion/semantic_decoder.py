from diffusers.models.resnet import ResnetBlock2D, Upsample2D
from diffusers.models.attention_processor import Attention # Or the specific Attention class you use
# from diffusers.models.unet_2d_blocks import UNetMidBlock2D, get_up_block # Original imports
import torch
import torch.nn as nn
import einops
from typing import Any, Dict, Optional, Tuple
import logging
import utils
# Dummy logger if not already defined
logger = logging.getLogger(__name__)
logger.setLevel(logging.WARN)
# logger.addHandler(logging.StreamHandler()) # To see warnings

# Custom get_up_block from your code, modified to pass text_embed_dim
def get_up_block(
    up_block_type: str,
    num_layers: int,
    in_channels: int,
    out_channels: int,
    prev_output_channel: int,
    temb_channels: int,
    add_upsample: bool,
    resnet_eps: float,
    resnet_act_fn: str,
    resolution_idx: Optional[int] = None,
    transformer_layers_per_block: int = 1, # This was in original diffusers, but not used here
    num_attention_heads: Optional[int] = None, # Used to derive attention_head_dim if None
    resnet_groups: Optional[int] = None,
    cross_attention_dim: Optional[int] = None, # This is general cross_attention_dim, we'll add specific for text
    text_embed_dim: Optional[int] = None, # NEW: For text cross-attention
    dual_cross_attention: bool = False, # Not used in this modification
    use_linear_projection: bool = False, # Not used in this modification
    only_cross_attention: bool = False, # Not used in this modification
    upcast_attention: bool = False, # Not used in this modification
    resnet_time_scale_shift: str = "default",
    attention_type: str = "default", # Not used in this modification
    resnet_skip_time_act: bool = False, # Not used in this modification
    resnet_out_scale_factor: float = 1.0, # Not used in this modification
    cross_attention_norm: Optional[str] = None, # Not used in this modification
    attention_head_dim: Optional[int] = None,
    upsample_type: Optional[str] = None, # Not used in this modification
    dropout: float = 0.0,
) -> nn.Module:
    if attention_head_dim is None:
        if num_attention_heads is None: # Ensure num_attention_heads is provided if attention_head_dim is None
            attention_head_dim = out_channels # Fallback, but should be set based on num_attention_heads
            logger.warn(
                f"attention_head_dim is None and num_attention_heads is None. Defaulting attention_head_dim to out_channels: {out_channels}. "
                "It's recommended to specify num_attention_heads or attention_head_dim."
            )
        else:
            attention_head_dim = out_channels // num_attention_heads
            logger.warn(
                f"attention_head_dim is None. Deriving it as out_channels // num_attention_heads: {out_channels} // {num_attention_heads} = {attention_head_dim}."
            )


    up_block_type_original = up_block_type # Keep original for class name matching
    up_block_type = up_block_type[7:] if up_block_type.startswith("UNetRes") else up_block_type
    
    if up_block_type == "UpDecoderBlock2D": # Remains unchanged as it has no attention
        return UpDecoderBlock2D(
            num_layers=num_layers,
            in_channels=in_channels,
            out_channels=out_channels,
            resolution_idx=resolution_idx,
            dropout=dropout,
            add_upsample=add_upsample,
            resnet_eps=resnet_eps,
            resnet_act_fn=resnet_act_fn,
            resnet_groups=resnet_groups,
            resnet_time_scale_shift=resnet_time_scale_shift,
            temb_channels=temb_channels,
        )
    elif up_block_type == "AttnUpDecoderBlock2D":
        return AttnUpDecoderBlock2D( # Will be modified to accept text_embed_dim
            num_layers=num_layers,
            in_channels=in_channels,
            out_channels=out_channels,
            resolution_idx=resolution_idx,
            dropout=dropout,
            add_upsample=add_upsample,
            resnet_eps=resnet_eps,
            resnet_act_fn=resnet_act_fn,
            resnet_groups=resnet_groups,
            attention_head_dim=attention_head_dim,
            resnet_time_scale_shift=resnet_time_scale_shift,
            temb_channels=temb_channels,
            text_embed_dim=text_embed_dim, # NEW: Pass text_embed_dim
        )

    raise ValueError(f"{up_block_type_original} does not exist.")


class UpDecoderBlock2D(nn.Module): # No changes to this class as it doesn't have attention
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        resolution_idx: Optional[int] = None,
        dropout: float = 0.0,
        num_layers: int = 1,
        resnet_eps: float = 1e-6,
        resnet_time_scale_shift: str = "default",  # default, spatial
        resnet_act_fn: str = "swish",
        resnet_groups: int = 32,
        resnet_pre_norm: bool = True,
        output_scale_factor: float = 1.0,
        add_upsample: bool = True,
        temb_channels: Optional[int] = None,
    ):
        super().__init__()
        resnets = []

        for i in range(num_layers):
            input_channels = in_channels if i == 0 else out_channels
            resnets.append(
                ResnetBlock2D(
                    in_channels=input_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    eps=resnet_eps,
                    groups=resnet_groups,
                    dropout=dropout,
                    time_embedding_norm=resnet_time_scale_shift,
                    non_linearity=resnet_act_fn,
                    output_scale_factor=output_scale_factor,
                    pre_norm=resnet_pre_norm,
                )
            )
        self.resnets = nn.ModuleList(resnets)

        if add_upsample:
            self.upsamplers = nn.ModuleList([Upsample2D(out_channels, use_conv=True, out_channels=out_channels)])
        else:
            self.upsamplers = None
        self.resolution_idx = resolution_idx

    def forward(
        self, hidden_states: torch.FloatTensor, temb: Optional[torch.FloatTensor] = None, scale: float = 1.0
    ) -> torch.FloatTensor:
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states, temb=temb) # Original code had scale=scale for resnet, but ResnetBlock2D doesn't accept it

        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                hidden_states = upsampler(hidden_states)
        return hidden_states


class AttnUpDecoderBlock2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        resolution_idx: Optional[int] = None,
        dropout: float = 0.0,
        num_layers: int = 1,
        resnet_eps: float = 1e-6,
        resnet_time_scale_shift: str = "default",
        resnet_act_fn: str = "swish",
        resnet_groups: int = 32,
        resnet_pre_norm: bool = True,
        attention_head_dim: int = 1,
        output_scale_factor: float = 1.0,
        add_upsample: bool = True,
        temb_channels: Optional[int] = None,
        text_embed_dim: Optional[int] = 768, # NEW: For text cross-attention
    ):
        super().__init__()
        resnets = []
        attentions = [] # Spatial Self-Attention
        self.add_attention = True
        if text_embed_dim is not None:
            cross_attentions = [] # NEW: Text Cross-Attention
        else:
            cross_attentions = None
            
        temp_attentions = [] # Temporal Self-Attention
        weights = []

        if attention_head_dim is None:
            logger.warn(
                f"attention_head_dim is None. Defaulting to out_channels: {out_channels} for AttnUpDecoderBlock2D."
            )
            attention_head_dim = out_channels # heads = 1

        for i in range(num_layers):
            input_channels = in_channels if i == 0 else out_channels

            resnets.append(
                ResnetBlock2D(
                    in_channels=input_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    eps=resnet_eps,
                    groups=resnet_groups,
                    dropout=dropout,
                    time_embedding_norm=resnet_time_scale_shift,
                    non_linearity=resnet_act_fn,
                    output_scale_factor=output_scale_factor,
                    pre_norm=resnet_pre_norm,
                )
            )
            # Spatial Self-Attention
            attentions.append(
                Attention(
                    query_dim=out_channels,
                    heads=out_channels // attention_head_dim,
                    dim_head=attention_head_dim,
                    rescale_output_factor=output_scale_factor,
                    eps=resnet_eps,
                    norm_num_groups=resnet_groups if resnet_time_scale_shift != "spatial" else None,
                    spatial_norm_dim=temb_channels if resnet_time_scale_shift == "spatial" else None,
                    residual_connection=True, # Important for self-attention
                    bias=True,
                    upcast_softmax=True,
                    _from_deprecated_attn_block=True,
                )
            )
            # NEW: Text Cross-Attention
            if text_embed_dim is not None:
                cross_attentions.append(
                    Attention(
                        query_dim=out_channels,
                        cross_attention_dim=text_embed_dim, # Text embedding dimension
                        heads=out_channels // attention_head_dim, # Can use same head config or make it different
                        dim_head=attention_head_dim,
                        rescale_output_factor=output_scale_factor,
                        eps=resnet_eps,
                        norm_num_groups=resnet_groups if resnet_time_scale_shift != "spatial" else None,
                        spatial_norm_dim=temb_channels if resnet_time_scale_shift == "spatial" else None,
                        residual_connection=True,
                        bias=True,
                        upcast_softmax=True,
                        _from_deprecated_attn_block=True, # Check if residual connection is needed here
                                                          # For cross-attn, residual is usually on the query.
                                                          # The Attention class handles this if its processor does.
                    )
                )

            # Temporal Self-Attention
            temp_attentions.append(
                Attention(
                    query_dim=out_channels, # Attending over time, channels are features
                    heads=out_channels // attention_head_dim,
                    dim_head=attention_head_dim,
                    rescale_output_factor=output_scale_factor,
                    eps=resnet_eps,
                    norm_num_groups=resnet_groups if resnet_time_scale_shift != "spatial" else None,
                    spatial_norm_dim=temb_channels if resnet_time_scale_shift == "spatial" else None,
                    residual_connection=True,
                    bias=True,
                    upcast_softmax=True,
                    _from_deprecated_attn_block=True,
                )
            )
            weights.append(nn.Parameter(torch.tensor([1.0, 0.0])))

        self.attentions = nn.ModuleList(attentions)
        if cross_attentions:
            self.cross_attentions = nn.ModuleList(cross_attentions)
        else:
            self.cross_attentions = None
        self.temp_attentions = nn.ModuleList(temp_attentions)
        self.resnets = nn.ModuleList(resnets)
        self.weights = nn.ParameterList(weights)

        if add_upsample:
            self.upsamplers = nn.ModuleList([Upsample2D(out_channels, use_conv=True, out_channels=out_channels)])
        else:
            self.upsamplers = None
        self.resolution_idx = resolution_idx

    def forward(
        self, 
        hidden_states: torch.FloatTensor, 
        temb: Optional[torch.FloatTensor] = None, 
        encoder_hidden_states: Optional[torch.FloatTensor] = None, # NEW: Text embeddings
        time: int = 1, # NEW: Number of frames per video clip
        scale: float = 1.0 # Original scale param, seems unused for attention cross_attention_kwargs
    ) -> torch.FloatTensor:
        
        # Prepare text embeddings: repeat for each frame if bsz mismatch
        if encoder_hidden_states is not None and self.cross_attentions:
            h = hidden_states.shape[2]
            w = hidden_states.shape[3]
            encoder_hidden_states = encoder_hidden_states.repeat_interleave(h*w, dim=0)

        for i in range(len(self.attentions)): # Loop over num_layers
            spatial_attn = self.attentions[i]
            text_cross_attn = self.cross_attentions[i] if self.cross_attentions and self.add_attention else None
            temp_attn = self.temp_attentions[i]
            weight_1 = self.weights[i][0]
            weight_2 = self.weights[i][1]
            resnet = self.resnets[i] # resnets[0] is already used

            hidden_states = resnet(hidden_states, temb)

            if self.add_attention and spatial_attn is not None: # Should always be true if add_attention
                hidden_states_after_spatial_self = spatial_attn(hidden_states, temb=temb)
                b_frames, c, h, w = hidden_states_after_spatial_self.shape
                num_videos = b_frames // time
                if num_videos == 0 and b_frames > 0:
                    logger.warn(f"Number of videos is zero (b_frames={b_frames}, time={time}). Skipping temporal attention logic in MidBlock.")
                    hidden_states = hidden_states_after_spatial_self
                else:
                    res_hidden_states = hidden_states_after_spatial_self.view(num_videos, time, c, h, w)
                    res_hidden_states = einops.rearrange(res_hidden_states, 'b t c h w -> (b h w) t c')
                    hidden_states_after_text_cross = text_cross_attn(
                        res_hidden_states,
                        encoder_hidden_states=encoder_hidden_states
                    )
                    hidden_states_after_text_cross = hidden_states_after_text_cross.view(num_videos, h, w, time, c)
                    hidden_states_after_text_cross = einops.rearrange(hidden_states_after_text_cross, 'b h w t c -> (b t) c h w')
                
                res_hidden_states_temporal = temp_attn(res_hidden_states, temb=temb)
                
                res_hidden_states_temporal = res_hidden_states_temporal.view(num_videos, h, w, time, c)
                res_hidden_states_temporal = einops.rearrange(res_hidden_states_temporal, 'b h w t c -> (b t) c h w')
                
                hidden_states = weight_1 * hidden_states_after_spatial_self + weight_2 * hidden_states_after_text_cross + (1-weight_1-weight_2)*res_hidden_states_temporal
            
        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                hidden_states = upsampler(hidden_states)
        return hidden_states


class UNetMidBlock2D(nn.Module): # Modified from your original to include text cross-attention
    def __init__(
        self,
        in_channels: int,
        temb_channels: int,
        dropout: float = 0.0,
        num_layers: int = 1,
        resnet_eps: float = 1e-6,
        resnet_time_scale_shift: str = "default",
        resnet_act_fn: str = "swish",
        resnet_groups: int = 32,
        attn_groups: Optional[int] = None, # For spatial self-attention norm
        resnet_pre_norm: bool = True,
        add_attention: bool = True, # Controls all attention types for simplicity here
        attention_head_dim: int = 1,
        output_scale_factor: float = 1.0,
        text_embed_dim: Optional[int] = 768, # NEW: For text cross-attention
    ):
        super().__init__()
        resnet_groups = resnet_groups if resnet_groups is not None else min(in_channels // 4, 32)
        self.add_attention = add_attention

        if attn_groups is None:
            attn_groups = resnet_groups if resnet_time_scale_shift == "default" else None

        if attention_head_dim is None:
            logger.warn(
                f"attention_head_dim is None in UNetMidBlock2D. Defaulting to in_channels: {in_channels}."
            )
            attention_head_dim = in_channels # heads = 1
            
        # Initial ResNet
        resnets = [
            ResnetBlock2D(
                in_channels=in_channels,
                out_channels=in_channels,
                temb_channels=temb_channels,
                eps=resnet_eps,
                groups=resnet_groups,
                dropout=dropout,
                time_embedding_norm=resnet_time_scale_shift,
                non_linearity=resnet_act_fn,
                output_scale_factor=output_scale_factor,
                pre_norm=resnet_pre_norm,
            )
        ]
        
        spatial_attentions = []
        text_cross_attentions = [] if text_embed_dim is not None and self.add_attention else None
        temp_attentions = []
        weights = []

        for _ in range(num_layers):
            if self.add_attention:
                spatial_attentions.append(
                    Attention(
                        query_dim=in_channels,
                        heads=in_channels // attention_head_dim,
                        dim_head=attention_head_dim,
                        rescale_output_factor=output_scale_factor,
                        eps=resnet_eps,
                        norm_num_groups=attn_groups,
                        spatial_norm_dim=temb_channels if resnet_time_scale_shift == "spatial" else None,
                        residual_connection=True, bias=True, upcast_softmax=True, _from_deprecated_attn_block=True,
                    )
                )
                if text_cross_attentions is not None:
                    text_cross_attentions.append(
                        Attention(
                            query_dim=in_channels,
                            cross_attention_dim=text_embed_dim,
                            heads=in_channels // attention_head_dim,
                            dim_head=attention_head_dim,
                            rescale_output_factor=output_scale_factor,
                            eps=resnet_eps, norm_num_groups=attn_groups, bias=True, upcast_softmax=True, _from_deprecated_attn_block=True,
                        )
                    )
                temp_attentions.append(
                    Attention(
                        query_dim=in_channels,
                        heads=in_channels // attention_head_dim,
                        dim_head=attention_head_dim,
                        rescale_output_factor=output_scale_factor,
                        eps=resnet_eps, norm_num_groups=attn_groups,
                        spatial_norm_dim=temb_channels if resnet_time_scale_shift == "spatial" else None,
                        residual_connection=True, bias=True, upcast_softmax=True, _from_deprecated_attn_block=True,
                    )
                )
                weights.append(nn.Parameter(torch.tensor([1.0, 0.0])))
            else: # If not adding attention, append None to keep list lengths consistent for zipping if that happens elsewhere
                spatial_attentions.append(None)
                if text_cross_attentions is not None: text_cross_attentions.append(None)
                temp_attentions.append(None)
                weights.append(None) # Or handle this logic more carefully if no attention

            # Subsequent ResNets
            resnets.append(
                ResnetBlock2D(
                    in_channels=in_channels, out_channels=in_channels, temb_channels=temb_channels,
                    eps=resnet_eps, groups=resnet_groups, dropout=dropout,
                    time_embedding_norm=resnet_time_scale_shift, non_linearity=resnet_act_fn,
                    output_scale_factor=output_scale_factor, pre_norm=resnet_pre_norm,
                )
            )

        self.resnets = nn.ModuleList(resnets)
        self.attentions = nn.ModuleList(spatial_attentions) # Spatial Self-Attentions
        if text_cross_attentions:
            self.cross_attentions = nn.ModuleList(text_cross_attentions) # Text Cross-Attentions
        else:
            self.cross_attentions = None
        self.temp_attentions = nn.ModuleList(temp_attentions) # Temporal Self-Attentions
        self.weights = nn.ParameterList(weights)


    def forward(self, 
                hidden_states: torch.FloatTensor, 
                temb: Optional[torch.FloatTensor] = None, 
                encoder_hidden_states: Optional[torch.FloatTensor] = None, # NEW
                time: int = 1 # NEW
               ) -> torch.FloatTensor:
        hidden_states = self.resnets[0](hidden_states, temb)

        # Prepare text embeddings
        if encoder_hidden_states is not None and self.cross_attentions:
            h = hidden_states.shape[2]
            w = hidden_states.shape[3]
            encoder_hidden_states = encoder_hidden_states.repeat_interleave(h*w, dim=0)
           
        for i in range(len(self.attentions)): # Loop over num_layers
            spatial_attn = self.attentions[i]
            text_cross_attn = self.cross_attentions[i] if self.cross_attentions and self.add_attention else None
            temp_attn = self.temp_attentions[i]
            weight_1 = self.weights[i][0]
            weight_2 = self.weights[i][1]
            resnet = self.resnets[i+1] # resnets[0] is already used

            if self.add_attention and spatial_attn is not None: # Should always be true if add_attention
                hidden_states_after_spatial_self = spatial_attn(hidden_states, temb=temb)
                b_frames, c, h, w = hidden_states_after_spatial_self.shape
                num_videos = b_frames // time
                if num_videos == 0 and b_frames > 0:
                    logger.warn(f"Number of videos is zero (b_frames={b_frames}, time={time}). Skipping temporal attention logic in MidBlock.")
                    hidden_states = hidden_states_after_spatial_self
                else:
                    res_hidden_states = hidden_states_after_spatial_self.view(num_videos, time, c, h, w)
                    res_hidden_states = einops.rearrange(res_hidden_states, 'b t c h w -> (b h w) t c')
                    
                    hidden_states_after_text_cross = text_cross_attn(
                        res_hidden_states,
                        encoder_hidden_states=encoder_hidden_states
                    )
                    hidden_states_after_text_cross = hidden_states_after_text_cross.view(num_videos, h, w, time, c)
                    hidden_states_after_text_cross = einops.rearrange(hidden_states_after_text_cross, 'b h w t c -> (b t) c h w')
                
                res_hidden_states_temporal = temp_attn(res_hidden_states, temb=temb)
                
                res_hidden_states_temporal = res_hidden_states_temporal.view(num_videos, h, w, time, c)
                res_hidden_states_temporal = einops.rearrange(res_hidden_states_temporal, 'b h w t c -> (b t) c h w')
                
                hidden_states = weight_1 * hidden_states_after_spatial_self + weight_2 * hidden_states_after_text_cross + (1-weight_1-weight_2)*res_hidden_states_temporal
            
            hidden_states = resnet(hidden_states, temb)
            
        return hidden_states


class DecoderSem(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        up_block_types: Tuple[str, ...] = ("UpDecoderBlock2D",),
        block_out_channels: Tuple[int, ...] = (64,),
        layers_per_block: int = 2,
        norm_num_groups: int = 32,
        act_fn: str = "silu",
        norm_type: str = "group",  # group, spatial
        text_embed_dim: Optional[int] = 768, # NEW: Dimension of text embeddings
    ):
        super().__init__()
        self.layers_per_block = layers_per_block
        self.text_embed_dim = text_embed_dim # Store it

        self.conv_in = nn.Conv2d(
            in_channels,
            block_out_channels[-1],
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.mid_block = None
        self.up_blocks = nn.ModuleList([])

        temb_channels = in_channels if norm_type == "spatial" else None # For SpatialNorm layer if used
         # Assuming temb is passed directly to blocks if needed, or handle appropriately

        # mid
        self.mid_block = UNetMidBlock2D(
            in_channels=block_out_channels[-1],
            resnet_eps=1e-6,
            resnet_act_fn=act_fn,
            output_scale_factor=1, # Check this. Original mid block had this.
            resnet_time_scale_shift="default" if norm_type == "group" else norm_type,
            attention_head_dim=block_out_channels[-1] , # Example: aim for 64-dim heads
            resnet_groups=norm_num_groups,
            temb_channels=temb_channels, # Or specific temb for mid block
            text_embed_dim=self.text_embed_dim, # NEW
            add_attention=True # Assuming mid block always has attention if it's a UNetMidBlock2D with Attn
        )

        # up
        reversed_block_out_channels = list(reversed(block_out_channels))
        output_channel = reversed_block_out_channels[0]
        for i, up_block_type in enumerate(up_block_types):
            prev_output_channel = output_channel
            output_channel = reversed_block_out_channels[i]
            is_final_block = i == len(block_out_channels) - 1

            # Derive attention_head_dim for get_up_block if not fixed globally
            # This uses the output_channel of the block to set head dim or num_heads
            # For simplicity, let's assume a fixed head dimension or derive it.
            # E.g., default_num_attention_heads = output_channel // 64 if output_channel >= 64 else 1
            # default_attention_head_dim = output_channel // default_num_attention_heads
            
            # Use a fixed head dimension for example, or pass num_attention_heads

            up_block = get_up_block(
                up_block_type,
                num_layers=self.layers_per_block + 1,
                in_channels=prev_output_channel,
                out_channels=output_channel,
                prev_output_channel=None, # This arg in get_up_block seems unused by your custom one
                add_upsample=not is_final_block,
                resnet_eps=1e-6,
                resnet_act_fn=act_fn,
                resnet_groups=norm_num_groups,
                attention_head_dim=output_channel, # Pass derived or fixed head_dim
                temb_channels=temb_channels, # Or specific temb for up blocks
                resnet_time_scale_shift=norm_type , # Corrected logic based on typical usage
                text_embed_dim=self.text_embed_dim, # NEW
            )
            self.up_blocks.append(up_block)
            # prev_output_channel = output_channel # This was correctly set before the loop iteration ends implicitly

        # out
        # Assuming SpatialNorm is defined elsewhere if norm_type == "spatial"
        if norm_type == "spatial":
            # self.conv_norm_out = SpatialNorm(block_out_channels[0], temb_channels_for_norm)
            logger.warn("SpatialNorm is not defined in this snippet. Falling back to GroupNorm for conv_norm_out.")
            self.conv_norm_out = nn.GroupNorm(num_channels=block_out_channels[0], num_groups=norm_num_groups, eps=1e-6)
        else:
            self.conv_norm_out = nn.GroupNorm(num_channels=block_out_channels[0], num_groups=norm_num_groups, eps=1e-6)
        
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv2d(block_out_channels[0], out_channels, 3, padding=1)
        self.gradient_checkpointing = False # As in original

    def forward(
        self, 
        sample: torch.FloatTensor, 
        time: int = 1, # number of frames
        text_embeddings: Optional[torch.FloatTensor] = None, # NEW: (bsz, 77, 768)
        latent_embeds: Optional[torch.FloatTensor] = None # Original latent_embeds, assuming it's temb
    ) -> torch.FloatTensor:
        r"""The forward method of the `Decoder` class."""
        temb = latent_embeds # Use latent_embeds as temb for consistency with block forward signatures

        sample = self.conv_in(sample)
        upscale_dtype = next(iter(self.up_blocks.parameters())).dtype # Fragile if up_blocks is empty

        # Gradient checkpointing logic (simplified from original, ensure it works with new args)
        if self.training and self.gradient_checkpointing:
            def create_custom_forward(module, *static_args): # Pass static args like time
                def custom_forward(*inputs): # inputs are hidden_states, temb, encoder_hidden_states
                    # module may not accept all of them if it's a resnet block etc.
                    # This needs careful handling based on what module expects
                    if isinstance(module, (UNetMidBlock2D, AttnUpDecoderBlock2D)):
                         # Assuming order: hidden_states, temb, encoder_hidden_states, time
                        return module(inputs[0], temb=inputs[1] if len(inputs) > 1 else None, 
                                      encoder_hidden_states=inputs[2] if len(inputs) > 2 else None, 
                                      time=static_args[0] if len(static_args) > 0 else 1)
                    else: # e.g. UpDecoderBlock2D or other blocks not expecting all args
                        return module(inputs[0], temb=inputs[1] if len(inputs) > 1 else None)
                return custom_forward

            # Check PyTorch version for checkpointing API
            is_torch_greater_equal_1_11 = True # Assume modern PyTorch for simplicity
            # try:
            #     from packaging import version
            #     is_torch_greater_equal_1_11 = version.parse(torch.__version__) >= version.parse("1.11.0")
            # except ImportError:
            #     pass


            if self.mid_block is not None:
                sample = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(self.mid_block, time), sample, temb, text_embeddings, use_reentrant=False if is_torch_greater_equal_1_11 else True # Or True
                )
            sample = sample.to(upscale_dtype)
            for up_block in self.up_blocks:
                sample = torch.utils.checkpoint.checkpoint(
                     create_custom_forward(up_block, time), sample, temb, text_embeddings, use_reentrant=False if is_torch_greater_equal_1_11 else True # Or True
                )
                sample = sample.to(upscale_dtype) # Added this line, often useful after checkpoint
        else:
            # middle
            if self.mid_block is not None:
                sample = self.mid_block(sample, temb=temb,encoder_hidden_states=text_embeddings, time=time)
            sample = sample.to(upscale_dtype)

            # up
            for up_block in self.up_blocks:
                if isinstance(up_block, (AttnUpDecoderBlock2D)): # Pass all relevant args
                    sample = up_block(sample, temb=temb, encoder_hidden_states=text_embeddings, time=time)
                else: # For UpDecoderBlock2D which doesn't expect encoder_hidden_states or time
                    sample = up_block(sample, temb=temb)


        # post-process
        if  temb is not None: # Assuming SpatialNorm takes temb
             # sample = self.conv_norm_out(sample, temb) # If SpatialNorm takes temb
             sample = self.conv_norm_out(sample) # Fallback if SpatialNorm doesn't take temb or GroupNorm
        else:
            sample = self.conv_norm_out(sample)
        sample = self.conv_act(sample)
        sample = self.conv_out(sample)

        return sample

if __name__ == "__main__":
    # Example:
    bsz = 2 # Batch size of videos
    time_steps = 5 # Number of frames per video
    
    # Decoder configuration
    decoder_model = DecoderVideo(
        in_channels=64, # Latent channels from video encoder
        out_channels=4, # Output channels (e.g., RGB)
        up_block_types=["AttnUpDecoderBlock2D", "AttnUpDecoderBlock2D", "AttnUpDecoderBlock2D"],
        block_out_channels=[32, 64,128], # Reversed in decoder: mid=128, up1_out=128, up2_out=64, up3_out=32
        layers_per_block=1, # num_layers in mid_block, layers_per_block+1 in up_blocks
        norm_num_groups=32,
        act_fn="silu",
        norm_type="group",
        text_embed_dim=768 # Standard CLIP text embedding dimension
    )
    utils.count_params(decoder_model)

    # Dummy input video latents (bsz*t, C, H, W)
    video_latents = torch.randn(bsz * time_steps, 64, 7, 7) 
    
    # Dummy text embeddings (bsz, seq_len, embed_dim)
    text_features = torch.randn(bsz, 77, 768)
    
    # Dummy temporal embeddings (e.g., time step embeddings for diffusion)
    # Shape might be (bsz*t, temb_dim) or (bsz, temb_dim) depending on use
    # For now, let's assume temb_channels_for_blocks is 0, so temb can be None
    # If temb_channels > 0, then it needs to be provided.
    # The original example had temb=None effectively in many places or used latent_embeds.
    # Let's assume temb is not strictly required by blocks if temb_channels=0 in their ResNet init
    example_temb = None 
    # If your resnet blocks require temb (temb_channels > 0 in their init), create a dummy temb:
    # temb_dim_example = 128 # example
    # example_temb = torch.randn(bsz * time_steps, temb_dim_example)


    print(f"Input video latents shape: {video_latents.shape}")
    print(f"Input text features shape: {text_features.shape}")

    output_frames = decoder_model(sample=video_latents, time=time_steps, text_embeddings=text_features)
    print(f"Output frames shape: {output_frames.shape}") # Expected: (bsz*t, out_channels, H_out, W_out)

    # For H_out, W_out:
    # Start 7x7.
    # Mid block: 7x7
    # UpBlock1 (Attn): in_channels=128, out_channels=128. Upsamples. 7x7 -> 14x14.
    # UpBlock2 (Attn): in_channels=128, out_channels=64. Upsamples. 14x14 -> 28x28.
    # UpBlock3 (Attn): in_channels=64, out_channels=32. No upsample (is_final_block=True). Stays 28x28.
    # So, expected H_out, W_out should be 28x28
    # Expected output: (bsz*time_steps, 3, 28, 28) -> (10, 3, 28, 28)````

<div align="center">
  <h2>SemVideo: Reconstructs What You Watch from Brain Activity via Hierarchical Semantic Guidance</h2>

<!-- 
[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b.svg?logo=arxiv)](https://arxiv.org/pdf/2511.04460)
[![Dataset](https://img.shields.io/badge/Dataset-HuggingFace-yellow?logo=huggingface)](https://huggingface.co/We-Math)
[![License](https://img.shields.io/badge/LICENSE-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-3100/) -->

</div>

<!-- --- -->


## 📣 Latest News
<!-- - **[Nov 7, 2026]**: 📄 Our paper is now available on [**arXiv**](https://arxiv.org/abs/2511.04460) and [**Hugging Face daily paper**](https://huggingface.co/papers/2511.04460). -->
- **[Feb 21, 2026]**: 📄 Our paper is now accepted by CVPR 2026.


---


## 📑 Contents

> [!NOTE]
> Quick navigation guide for exploring **SemVideo**

- [💡 Overview](#-overview)
- [🚀 Quick Start](#-quick-start)
- [🏆 Experiments Results](#-experiments-results)
- [📄 Citation](#-citation)
- [🤝 Acknowledge](#-acknowledge)
- [📞 Contact](#-contact)




---


## 💡 Overview



**SemVideo** is a state-of-the-art fMRI-to-video reconstruction framework that decodes dynamic visual experiences from brain activity using **Hierarchical Semantic Guidance**. Unlike previous methods that often suffer from object appearance mismatches or poor motion coherence, SemVideo aligns brain signals with multi-level semantic cues to ensure both visual and temporal fidelity.


### 📂 Datasets


<div align="center">

| Dataset | Description | Download |
|---------|-------------|----------|
| **CC2017-SE**    | Building upon the original dataset, we apply **SemMiner** to generate three types of semantic descriptions. | Coming soon |


</div>






---

## 🚀 Quick Start

Code Coming Soon !
<!-- 
### Installation

```bash
conda create -n vthinker python=3.10
conda activate vthinker
pip install -e .
```


### Training
Download the perception dataset ([V-Perception-40K](https://huggingface.co/datasets/We-Math/V-Perception-40K)), SFT dataset ([V-Interaction-400K](https://huggingface.co/datasets/We-Math/V-Interaction-400K)),  RL dataset ([WeMath 2.0](https://huggingface.co/datasets/We-Math/V-Interaction-400K), [MMK12](https://huggingface.co/datasets/FanqingM/MMK12), [ThinkLite](https://huggingface.co/datasets/russwang/ThinkLite-VL-hard-11k)) to the data folder and modify the image path as needed to match your coding environment.

Please ensure you have modified the model and dataset paths in the script to match your environment.
```bash
# Perception Alignment
sh scripts/perception.sh
```
```bash
# Interactive Reasoning (SFT + RL).
sh scripts/sft.sh
sh scripts/rl.sh
```

### Inference
Environment setup for eval
```bash
pip install --upgrade vllm
```
Download the [VTBench](https://huggingface.co/datasets/We-Math/VTBench) to the data folder and corresponding images to the `eval/vtbench_IR`, `eval/vtbench_IGI`, `eval/vtbench_Perception` folder.

Please ensure you have modified the model paths in the script to match your environment.
```bash
# Run on VTBench
cd eval/vtbench_IR
sh run.sh
```
Download the [MathVison](https://huggingface.co/datasets/We-Math/VTBench), [WeMath](https://huggingface.co/datasets/We-Math/We-Math), [VisuLogic](https://huggingface.co/datasets/VisuLogic/VisuLogic/tree/main) to the data folder and modify the image path as needed to match your coding environment.

For Visulogic, you also need to download the corresponding [VisuLogic images](https://huggingface.co/datasets/VisuLogic/VisuLogic) to the `eval/visulogic` folder.
```bash
# Run on general benchmarks
cd eval/mathvision
python src/run_vthinker.py --benchmark mathvision --eval
``` -->

---

## 🏆 Experiments Results

> ### Quantitative Results

  <div align="center">
    <img width="650"  alt="Qualitative Analysis" src="asserts\results.png" />
  </div>



> ### Qualitative Results

  <div align="center">
    <img width="650"  alt="Qualitative Analysis" src="asserts\samples.png" />
  </div>

---

## 📄 Citation

arxiv coming soon.
<!-- ```bibtex
@article{qiao2025v,
  title={V-Thinker: Interactive Thinking with Images},
  author={Qiao, Runqi and Tan, Qiuna and Yang, Minghan and Dong, Guanting and Yang, Peiqing and Lang, Shiqiang and Wan, Enhui and Wang, Xiaowan and Xu, Yida and Yang, Lan and others},
  journal={arXiv preprint arXiv:2511.04460},
  year={2025}
}

``` -->

---

## 🤝 Acknowledge

This inference and part training implementation builds upon [**Neuroclip**](https://github.com/gongzix/NeuroClips), while our eval codes part from Mind-Animator. SemMiner are builds upon [**Qwen2.5-VL**](https://github.com/QwenLM/Qwen2.5-VL). 


---

## 📞 Contact

For any questions or feedback, please reach out to us at yangminghan@bupt.edu.cn
---

## 📄 License

This project is released under the [MIT License](LICENSE).
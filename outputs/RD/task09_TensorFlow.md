---
type: 产品
created: 2024-01-15
updated: 2024-06-01
标签:
  - TensorFlow
  - 产品
  - 机器学习
---

# TensorFlow

> TensorFlow 是一个由 Google 开发的开源机器学习框架，用于深度学习模型的训练与部署。

## 概述

TensorFlow 是由 Google Brain Team 和 TensorFlow 团队维护的开源机器学习框架。该框架支持从研究到生产的完整机器学习工作流，包括模型构建、训练、部署和推理。

## 版本信息

- **最新稳定版本**: 2.17.0（截至 2024 年）
- **源代码仓库**: [github.com/tensorflow/tensorflow](https://github.com/tensorflow/tensorflow)

## 主要功能

- **深度学习模型训练与部署**：支持构建和训练各种深度学习模型，并可将模型部署到多种环境
- **Keras 集成**：内置 Keras API，提供高层次的神经网络构建接口
- **TensorFlow Lite**：支持移动端和边缘设备的模型部署与推理
- **TensorFlow.js**：支持在浏览器中运行机器学习模型
- **分布式训练**：通过 `tf.distribute` 模块实现多设备、多机分布式训练

## 依赖要求

- **Python**: 3.9 或更高版本
- **NumPy**: 必需
- **CUDA**: 可选（用于 GPU 加速）

## 相关项目

- [Keras](Keras.md) — 高层神经网络 API，已集成至 TensorFlow
- [TensorFlow Extended (TFX)](TensorFlow_Extended.md) — 生产级机器学习流水线框架
- [JAX](JAX.md) — Google 开发的另一机器学习框架，与 TensorFlow 互补

## 维护团队

- **Google Brain Team**
- **TensorFlow 团队**

## 参考来源

- TensorFlow 官方网站及 GitHub 仓库（访问时间：2024 年）
============
Introduction
============

-----------
Motivations
-----------

Over the past decade, Deep Neural Networks (DNNs) have emerged as an important class of Machine Learning (ML) models, capable of achieving state-of-the-art performance across many domains ranging from natural language processing [SUTSKEVER2014]_ to computer vision [REDMON2016]_ to computational neuroscience [LEE2017]_. The strength of these models lies in their hierarchical structure, composed of a sequence of parametric (e.g., convolutional) and non-parametric (e.g., rectified linearity) *layers*. This pattern, though notoriously computationally expensive, also generates a large amount of highly parallelizable work particularly well suited for multi- and many- core processors.
在过去十年中，深度神经网络（DNNs）已成为一类重要的机器学习（ML）模型，能够在从自然语言处理 [SUTSKEVER2014]_ 到计算机视觉 [REDMON2016]_ 再到计算神经科学 [LEE2017]_ 等多个领域实现最先进的性能。这些模型的优势在于其层次结构，由一系列参数化（例如卷积）和非参数化（例如整流线性）层组成。尽管这种模式计算成本极高，但它也产生了大量高度并行化的工作，特别适合多核和众核处理器。

As a consequence, Graphics Processing Units (GPUs) have become a cheap and accessible resource for exploring and/or deploying novel research ideas in the field. This trend has been accelerated by the release of several frameworks for General-Purpose GPU (GPGPU) computing, such as CUDA and OpenCL, which have made the development of high-performance programs easier. Yet, GPUs remain incredibly challenging to optimize for locality and parallelism, especially for computations that cannot be efficiently implemented using a combination of pre-existing optimized primitives. To make matters worse, GPU architectures are also rapidly evolving and specializing, as evidenced by the addition of tensor cores to NVIDIA (and more recently AMD) micro-architectures.
因此，图形处理单元（GPUs）已成为探索和/或部署该领域新研究思路的廉价且易于获取的资源。通用图形处理单元（GPGPU）计算的多个框架（如 CUDA 和 OpenCL）的发布加速了这一趋势，这些框架使高性能程序的开发变得更加容易。然而，针对局部性和并行性优化 GPU 仍然极具挑战性，特别是对于无法使用预先存在的优化原语组合高效实现的计算。更糟糕的是，GPU 架构也在快速发展和专业化，NVIDIA（以及最近的 AMD）微架构中添加张量核心就是明证。

This tension between the computational opportunities offered by DNNs and the practical difficulty of GPU programming has created substantial academic and industrial interest for Domain-Specific Languages (DSLs) and compilers. Regrettably, these systems -- whether they be based on polyhedral machinery (e.g., Tiramisu [BAGHDADI2021]_, Tensor Comprehensions [VASILACHE2018]_) or scheduling languages (e.g., Halide [JRK2013]_, TVM [CHEN2018]_) -- remain less flexible and (for the same algorithm) markedly slower than the best handwritten compute kernels available in libraries like `cuBLAS <https://docs.nvidia.com/cuda/cublas/index.html>`_, `cuDNN <https://docs.nvidia.com/deeplearning/cudnn/api/index.html>`_ or `TensorRT <https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html>`_.
深度神经网络（DNNs）带来的计算机遇与GPU编程的实际困难之间的这种矛盾，引发了学术界和工业界对领域特定语言（DSLs）及编译器的浓厚兴趣。遗憾的是，这些系统——无论是基于多面体机制（例如 Tiramisu [BAGHDADI2021]、Tensor Comprehensions [VASILACHE2018]）还是调度语言（例如 Halide [JRK2013]、TVM [CHEN2018]）——在灵活性上仍显不足，并且（对于相同算法）明显慢于 cuBLAS <https://docs.nvidia.com/cuda/cublas/index.html>、cuDNN <https://docs.nvidia.com/deeplearning/cudnn/api/index.html> 或 TensorRT <https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html>_ 等库中可用的最佳手写计算内核。

The main premise of this project is the following: programming paradigms based on blocked algorithms [LAM1991]_ can facilitate the construction of high-performance compute kernels for neural networks. We specifically revisit traditional "Single Program, Multiple Data" (SPMD [AUGUIN1983]_) execution models for GPUs, and propose a variant in which programs -- rather than threads -- are blocked. For example, in the case of matrix multiplication, CUDA and Triton differ as follows:
该项目的主要前提如下：基于分块算法 [LAM1991]_ 的编程范式可以促进神经网络高性能计算内核的构建。我们重新审视了适用于 GPU 的传统"单程序多数据"（SPMD [AUGUIN1983]_）执行模型，并提出了一种变体，其中被分块的是程序而非线程。例如，在矩阵乘法的情况下，CUDA 和 Triton 的区别如下：
.. table::
    :widths: 50 50

    +-----------------------------------------------------+-----------------------------------------------------+
    | CUDA Programming Model                              | Triton Programming Model                            |
    |                                                     |                                                     |
    | (Scalar Program, Blocked Threads)                   | (Blocked Program, Scalar Threads)                   |
    +=====================================================+=====================================================+
    |                                                     |                                                     |
    |.. code-block:: C                                    |.. code-block:: C                                    |
    |                                                     |   :force:                                           |
    |                                                     |                                                     |
    |   #pragma parallel                                  |   #pragma parallel                                  |
    |   for(int m = 0; m < M; m++)                        |   for(int m = 0; m < M; m += MB)                    |
    |   #pragma parallel                                  |   #pragma parallel                                  |
    |   for(int n = 0; n < N; n++){                       |   for(int n = 0; n < N; n += NB){                   |
    |     float acc = 0;                                  |     float acc[MB, NB] = 0;                          |
    |     for(int k = 0; k < K; k++)                      |     for(int k = 0; k < K; k += KB)                  |
    |       acc += A[m, k] * B[k, n];                     |       acc +=  A[m:m+MB, k:k+KB]                     |
    |                                                     |             @ B[k:k+KB, n:n+NB];                    |
    |     C[m, n] = acc;                                  |     C[m:m+MB, n:n+NB] = acc;                        |
    |   }                                                 |   }                                                 |
    |                                                     |                                                     |
    +-----------------------------------------------------+-----------------------------------------------------+
    | |pic1|                                              | |pic2|                                              |
    +-----------------------------------------------------+-----------------------------------------------------+


.. |pic1| image:: cuda-parallel-matmul.png

.. |pic2| image:: triton-parallel-matmul.png

A key benefit of this approach is that it leads to block-structured iteration spaces that offer programmers more flexibility than existing DSLs when implementing sparse operations, all while allowing compilers to aggressively optimize programs for data locality and parallelism.
这种方法的一个关键优势在于，它产生了分块结构的迭代空间。这使得程序员在实现稀疏操作时，比现有 DSL（领域特定语言）具有更大的灵活性，同时还能让编译器针对数据局部性和并行性对程序进行积极优化。

----------
Challenges
----------

The main challenge posed by our proposed paradigm is that of work scheduling, i.e., how the work done by each program instance should be partitioned for efficient execution on modern GPUs. To address this issue, the Triton compiler makes heavy use of *block-level data-flow analysis*, a technique for scheduling iteration blocks statically based on the control- and data-flow structure of the target program. The resulting system actually works surprisingly well: our compiler manages to apply a broad range of interesting optimization automatically (e.g., automatic coalescing, thread swizzling, pre-fetching, automatic vectorization, tensor core-aware instruction selection, shared memory allocation/synchronization, asynchronous copy scheduling). Of course doing all this is not trivial; one of the purposes of this guide is to give you a sense of how it works.
我们提出的范式所带来的主要挑战是工作调度问题，即如何将每个程序实例的工作进行划分，以在现代 GPU 上高效执行。为了解决这个问题，Triton 编译器大量使用了 块级数据流分析，这是一种基于目标程序的控制流和数据流结构来静态调度迭代块的技术。最终的系统效果出人意料地好：我们的编译器能够自动应用多种有趣的优化（例如，自动合并、线程重排、预取、自动向量化、张量核感知的指令选择、共享内存分配/同步、异步复制调度）。当然，做到这一切并非易事；本指南的目的之一就是让你了解它是如何工作的。

术语解析：
英文术语	中文翻译	说明
work scheduling	工作调度	如何将计算任务分配给 GPU 线程
block-level data-flow analysis	块级数据流分析	Triton 核心优化技术
control-flow	控制流	程序执行的分支和顺序
data-flow	数据流	数据在程序中的流动和依赖
automatic coalescing	自动合并	优化内存访问模式
thread swizzling	线程重排	重新组织线程映射
pre-fetching	预取	提前加载数据到缓存
tensor core-aware	张量核感知	自动利用 Tensor Core 硬件
asynchronous copy scheduling	异步复制调度	隐藏数据传输延迟

----------
References
----------

.. [SUTSKEVER2014] I. Sutskever et al., "Sequence to Sequence Learning with Neural Networks", NIPS 2014
.. [REDMON2016] J. Redmon et al., "You Only Look Once: Unified, Real-Time Object Detection", CVPR 2016
.. [LEE2017] K. Lee et al., "Superhuman Accuracy on the SNEMI3D Connectomics Challenge", ArXiV 2017
.. [BAGHDADI2021] R. Baghdadi et al., "Tiramisu: A Polyhedral Compiler for Expressing Fast and Portable Code", CGO 2021
.. [VASILACHE2018] N. Vasilache et al., "Tensor Comprehensions: Framework-Agnostic High-Performance Machine Learning Abstractions", ArXiV 2018
.. [JRK2013] J. Ragan-Kelley et al., "Halide: A Language and Compiler for Optimizing Parallelism, Locality, and Recomputation in Image Processing Pipelines", PLDI 2013
.. [CHEN2018] T. Chen et al., "TVM: An Automated End-to-End Optimizing Compiler for Deep Learning", OSDI 2018
.. [LAM1991] M. Lam et al., "The Cache Performance and Optimizations of Blocked Algorithms", ASPLOS 1991
.. [AUGUIN1983] M. Auguin et al., "Opsila: an advanced SIMD for numerical analysis and signal processing", EUROMICRO 1983

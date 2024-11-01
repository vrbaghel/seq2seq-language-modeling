# Distributed Seq2Seq Language Modeling

## Overview
This project is a distributed deep learning framework for training large-scale sequence-to-sequence (Seq2Seq) language models on **Apache Spark**. It leverages the **DeepLearning4J (DL4J)** library to perform parallel model training across cluster executors, enabling the training of complex LSTM-based models on extensive datasets.

## Key Features
- **Distributed Training Engine**: Implements **Parameter Averaging** for synchronous model weight updates across a Spark cluster.
- **Spark-Native Tokenization**: Utilizes sliding-window tokenization to process text corpora into high-volume training samples directly on Spark RDDs.
- **Pre-trained Vector Integration**: Seamlessly integrates high-dimensional Word2Vec embeddings (e.g., from **VectorSense**) for enhanced semantic modeling.
- **Metrics-Driven Training**: Detailed performance monitoring, including accuracy, precision, recall, and F1-score tracking through iterative validation.

## Technical Architecture
The project follows a partitioned data strategy for distributed intelligence:
1.  **Distributed Preprocessing**: Spark partitions input data and applies overlapping token windows in parallel.
2.  **Parallel Model Fit**: `SparkDl4jMultiLayer` orchestrates the training of an LSTM-based encoder-decoder architecture across multiple worker nodes.
3.  **Synchronized Aggregation**: Worker-side gradients are aggregated through the Parameter Averaging Master, ensuring global model convergence.

## Performance Analysis
The framework includes comprehensive tracking for distributed training efficiency:
- **Master Metrics**: Fit times, broadcast creation, and aggregation overhead.
- **Worker Metrics**: Mini-batch processing times, initial model load, and RDD partitioning stats.

## Installation & Running

### Requirements
- **Apache Spark** (2.x/3.x)
- **Scala** 2.12
- **DeepLearning4J**

### Build
Generate a standalone JAR for cluster submission:
```bash
sbt assembly
```

### Spark Submission
Deploy the model on a Spark cluster:
```bash
spark-submit --master spark://<cluster-url> \
    --executor-memory 4G \
    --total-executor-cores 4 \
    target/scala-2.12/seq2seq-language-modeling-assembly.jar
```

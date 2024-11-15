package org.vinayakbaghel.app

import config.AppConfig
import logger.AppLogger
import models.TransformerModel
import slidingwindow.SlidingWindow
import vectors.WordVectorObject

import org.apache.hadoop.conf.{Configuration, Configured}
import org.apache.hadoop.util.{Tool, ToolRunner}
import org.apache.spark.sql.SparkSession
import org.apache.spark.storage.StorageLevel
import org.deeplearning4j.optimize.api.TrainingListener
import org.deeplearning4j.optimize.listeners.ScoreIterationListener
import org.deeplearning4j.spark.impl.multilayer.SparkDl4jMultiLayer
import org.deeplearning4j.spark.impl.paramavg.ParameterAveragingTrainingMaster
import org.deeplearning4j.util.ModelSerializer
import org.nd4j.evaluation.regression.RegressionEvaluation

import java.io.File
import java.util
import scala.collection.mutable.ArrayBuffer
import scala.io.{BufferedSource, Source}
import org.deeplearning4j.models.embeddings.wordvectors.WordVectors

class Driver extends Configured with Tool {
  def run(args: Array[String]): Int = {
  //  mandatory configuration
    // init logger
    AppLogger.init()
    val LOGGER = AppLogger.logger

    // init spark session
    val sparkSession = SparkSession
      .builder()
      .appName("LLM")
      .master("local[*]")
      .config("spark.executor.memory", "4g")
      .config("spark.driver.memory", "4g")
      .getOrCreate()

    // init spark context
    val sc = sparkSession.sparkContext

    // start timer
    val startTime: Long = System.currentTimeMillis()

    try {
      LOGGER.info("Loading word2Vec model")
      WordVectorObject.init()
    } catch {
      case e: Exception =>
        LOGGER.error(s"Error loading word2Vec model : ${e.getMessage}")
        // clean up
        sc.stop()
        sparkSession.close()
        // exit
        return 1
    }

    // load word2Vec model
    val wordVectors = WordVectorObject.getInstance
    // Get the embedding dimension from the word2Vec model.
    val embeddingDim: Int = WordVectorObject.getEmbeddingDim()

    // Broadcast the word2Vec model to all nodes
    val wordVectorsBc = sc.broadcast(wordVectors)
    // Object to process the input data and create sliding windows
    val slidingWindowProcessor = new SlidingWindow(embeddingDim)

    // Read input data from file
   val linesRdd = sparkSession.read.text(AppConfig.inputDataFilePath).rdd

    // Create an RDD of DataSets from the input data
    // Each record is a sentence split into individual words
    // The words are then processed to create a sequence of embeddings and targets
    // The embeddings are generated using the word2Vec model
    // The targets are the next word in the sequence
    // The sequence is of length windowSize
    // The DataSets are then flattened into a single RDD
    val flatDataSetRDD = linesRdd.flatMap(line => {
      val tokens = line.mkString(" ").split(" ")
      slidingWindowProcessor.createSlidingWindowWithPositionalEmbeddings(
        tokens,
        AppConfig.windowSize,
        wordVectorsBc
      )
    })

    // Persist the RDD in memory
    flatDataSetRDD.persist(StorageLevel.MEMORY_ONLY_SER)

    val scEndTime: Long = System.currentTimeMillis()
    LOGGER.info(
      s"Sliding Window Computation Completed in ${(scEndTime - startTime) / (1000 * 60)} minutes."
    )

    // Create the model
    // The model is a multi layer network with 2 LSTMs and an RNN output layer
    // The input dimension is the embedding dimension
    // The number of hidden units is 128
    // The output dimension is the number of words in the vocabulary
    val model = TransformerModel.createModel(
      embeddingDim,
      128,
      wordVectors.vocab().numWords()
    )

    // Create a training master to distribute the training process
    // The training master uses parameter averaging to synchronize the model weights
    // The training master is configured with the following parameters:
    // - Number of workers: The number of nodes to distribute the training process to
    // - Batch size per worker: The batch size to process on each node
    // - Averaging frequency: The frequency at which the model weights are synchronized
    // - Prefetch batches: The number of batches to prefetch for each node
    val trainingMaster =
      new ParameterAveragingTrainingMaster.Builder(AppConfig.numWorkers)
        .batchSizePerWorker(AppConfig.workerBatchSize)
        .averagingFrequency(AppConfig.workerFrequency)
        .workerPrefetchNumBatches(AppConfig.numPrefetchBatces)
        .build()


    // Create a SparkDl4jMultiLayer model from the DL4J model and the training master
    // The SparkDl4jMultiLayer model is used to distribute the training process
    // to multiple nodes
    val sparkModel = new SparkDl4jMultiLayer(sc, model, trainingMaster)

    // Enable collection of training statistics for the SparkDl4jMultiLayer model
    // The training statistics include metrics such as the loss and accuracy
    // of the model on the training data
    sparkModel.setCollectTrainingStats(true)

    // Create a list of training listeners to track the model's performance during training
    // The ScoreIterationListener is used to log the model's loss at each iteration
    val listeners = new util.ArrayList[TrainingListener]()
    listeners.add(new ScoreIterationListener(10))

    val epochTimes = ArrayBuffer[Long]()
    val numEpochs = AppConfig.numEpochs
    for (epoch <- 0 until numEpochs) {
      val epochStartTime = System.currentTimeMillis()

      // Train the model on the training data
      sparkModel.fit(flatDataSetRDD)

      // Log the model's training stats at the end of each epoch
      LOGGER.info(s"Completed Epoch ${epoch}")

      val epochEndTime = System.currentTimeMillis()
      val epochDuration = epochEndTime - epochStartTime
      epochTimes += epochDuration
      LOGGER.info(s"Epoch ${epoch} time : ${epochDuration} ms")
      LOGGER.info(s"Performing evaluation for epoch ${epoch}")

      // Collect validation data to the driver
      val validationDataList = flatDataSetRDD.collect()

      // Initialize the evaluation object
      val evaluation = new RegressionEvaluation(
        wordVectorsBc.value.vocab().numWords()
      )

      // Perform predictions and compute evaluation metrics
      for (dataSet <- validationDataList) {
        val predictions = model.output(dataSet.getFeatures, false)
        evaluation.eval(dataSet.getLabels, predictions)
      }
      // Initialize variables to accumulate metrics
     val totalMetrics = (0 until embeddingDim).map { i =>
       (evaluation.meanSquaredError(i),
        evaluation.rootMeanSquaredError(i),
        evaluation.meanAbsoluteError(i),
        evaluation.rSquared(i))
     }.reduce((a, b) => (a._1 + b._1, a._2 + b._2, a._3 + b._3, a._4 + b._4))

     val avgMeanSquaredError = totalMetrics._1 / embeddingDim
     val avgRootMeanSquaredError = totalMetrics._2 / embeddingDim
     val avgMeanAbsoluteError = totalMetrics._3 / embeddingDim
     val avgRSquared = totalMetrics._4 / embeddingDim

     // Log the metrics
     LOGGER.info(s"Epoch $epoch Evaluation Metrics:")
     LOGGER.info(f"Average MSE: $avgMeanSquaredError%.4f")
     LOGGER.info(f"Average RMSE: $avgRootMeanSquaredError%.4f")
     LOGGER.info(f"Average MAE: $avgMeanAbsoluteError%.4f")
     LOGGER.info(f"Average R2: $avgRSquared%.4f")
   }

    // Log average time per epoch
    val averageEpochTime = epochTimes.sum / epochTimes.length
    LOGGER.info(s"Average epoch time: $averageEpochTime ms")

    // Log Spark-specific metrics
    val totalExecutors = sc.getExecutorMemoryStatus.size
    LOGGER.info(s"Total executors: $totalExecutors")

    // Log executor memory status
    sc.getExecutorMemoryStatus.foreach {
      case (executorId, (maxMemory, remainingMemory)) =>
        LOGGER.info(
          s"Executor $executorId - Max Memory: $maxMemory bytes, Remaining Memory: $remainingMemory bytes"
        )
    }

    // Log data shuffling and partitioning statistics
    val numPartitions = flatDataSetRDD.getNumPartitions
    LOGGER.info(s"Number of partitions: $numPartitions")

    // Save the model to the specified location
    // The model is saved to the disk in its current state
    // The saveUpdate parameter is set to true to indicate that the model should be saved in an
    // updateable format, i.e. the model can be loaded and updated later
    ModelSerializer.writeModel(
      sparkModel.getNetwork,
      new File(AppConfig.llmModelPath),
      true
    )

    // export training stats to files
    val trainingStats = sparkModel.getSparkTrainingStats
    trainingStats.exportStatFiles("output", sc)

    // end timing
    val endTime: Long = System.currentTimeMillis()
    LOGGER.info(
      s"Training Completed in ${(endTime - scEndTime) / (1000 * 60)} minutes."
    )

    // Load the trained model
    val trainedModel = TransformerModel.loadPretrainedModel(AppConfig.llmModelPath)

    // Generate a sentence using the trained model
    // The sentence is generated by providing a query string and the number of words to generate
    val generatedSentence = TransformerModel.generateSentence(
      AppConfig.sentenceQuery,
      model = trainedModel,
      embeddingDim,
      AppConfig.wordsToGen
    )
    LOGGER.info(s"Generated Sentence : ${generatedSentence}")
    sc.stop()
    0
  }
}

object Driver {
  def main(args: Array[String]): Unit = {
    val status: Int = ToolRunner.run(new Configuration(), new Driver(), args)
    System.exit(status)
  }
}

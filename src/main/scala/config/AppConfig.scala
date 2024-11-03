package org.vinayakbaghel.app
package config

import com.typesafe.config.ConfigFactory

object AppConfig {
  private val config = ConfigFactory.load()

//  paths
  val workingDir: String = System.getProperty("user.dir")
  val inputDataFilePath = config.getString("app.inputFilePath")
  val embeddingsFilePath = config.getString("app.embeddingsFilePath")
  val llmModelPath = config.getString("app.llmModelPath")

//  sliding window config
  val windowSize = config.getString("app.windowSize").toInt
  val defaultDim = config.getString("app.defaultDim").toInt

//  training config
  val batchSize = config.getString("training.batchSize").toInt
  val numEpochs = config.getString("training.numEpochs").toInt

//  training with spark
  val numWorkers = config.getString("spark.numWorkers").toInt
  val workerBatchSize = config.getString("spark.batchSize").toInt
  val workerFrequency = config.getString("spark.frequency").toInt
  val numPrefetchBatces = config.getString("spark.numPrefetchBatches").toInt

//  testing
  val sentenceQuery = config.getString("testing.query")
  val wordsToGen = config.getString("testing.maxWords").toInt}

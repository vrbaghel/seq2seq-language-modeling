package org.vinayakbaghel.app
package vectors

import org.apache.hadoop.fs.{FileSystem, Path}
import org.apache.hadoop.conf.Configuration
import org.apache.spark.SparkContext
import org.apache.spark.broadcast.Broadcast
import org.deeplearning4j.models.embeddings.loader.WordVectorSerializer
import org.deeplearning4j.models.embeddings.wordvectors.WordVectors
import org.vinayakbaghel.app.config.AppConfig

import java.io.File
import java.lang.IllegalStateException

// Object to hold the word vectors model.
object WordVectorObject {
  @volatile private var instance: WordVectors = _

// Initialize the word vectors model by loading it from the specified file.
  def init(): Unit = {
    if (instance == null) {
      // Synchronize the initialization to ensure thread safety.
      synchronized {
        instance = WordVectorSerializer.loadTxtVectors(
          new File(AppConfig.embeddingsFilePath)
        )
      }
    }
  }

  /** Get the instance of the word vectors model.
    *
    * @return
    *   The instance of the word vectors model.
    * @throws IllegalStateException
    *   if the model is not initialized.
    */
  def getInstance: WordVectors = {
    if (instance == null)
      throw new IllegalStateException("Word Vectors not initialized")
    instance
  }

  /**
    * Get the dimension of the word embeddings.
    *
    * @return
    *   The dimension of the word embeddings.
    * @throws IllegalStateException
    *   if the model is not initialized.
    */
  def getEmbeddingDim(): Int = {
    if (instance == null)
      throw new IllegalStateException("Word Vectors not initialized")

    // Get a sample token from the vocabulary
    val iterator = instance.vocab().words().iterator()

    // Check if the vocabulary is empty
    if (iterator.hasNext) {
      // Get the length of the word vector
      val sampleToken = iterator.next()
      val vector = instance.getWordVector(sampleToken)

      // If the vector is not null, return the length
      if (vector != null) vector.length
      // Otherwise, return the default dimension
      else AppConfig.defaultDim
    } else {
      // Return the default dimension if the vocabulary is empty
      AppConfig.defaultDim
    }
  }
}

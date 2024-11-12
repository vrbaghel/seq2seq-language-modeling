package org.vinayakbaghel.app
package slidingwindow

import org.apache.spark.broadcast.Broadcast
import org.deeplearning4j.models.embeddings.wordvectors.WordVectors
import org.nd4j.linalg.api.ndarray.INDArray
import org.nd4j.linalg.dataset.DataSet
import org.nd4j.linalg.factory.Nd4j

import scala.collection.mutable.ListBuffer

/** A class to generate sliding windows of sequences of tokens and their
  * corresponding embeddings. The class also computes positional embeddings and
  * combines them with the input embeddings to generate input and target arrays
  * for training a sequence to sequence model.
  *
  * @param embeddingDim
  *   The dimension of the input embeddings.
  */
class SlidingWindow(embeddingDim: Int) extends Serializable {

  /** Generates a list of DataSets for the given sequence of tokens and window
    * size.
    *
    * @param tokens
    *   The sequence of tokens.
    * @param windowSize
    *   The size of the sliding window.
    * @param wordVectors
    *   The broadcasted word vectors model.
    * @return
    *   A list of DataSets, each containing an input array and a target array.
    */
  def createSlidingWindowWithPositionalEmbeddings(
      tokens: Array[String],
      windowSize: Int,
      wordVectors: Broadcast[WordVectors]
  ): List[DataSet] = {
    val dataSet = ListBuffer[DataSet]()
    val numWords = wordVectors.value.vocab().numWords()
    for (i <- 0 until (tokens.length - windowSize)) {
      val inputWindow = tokens.slice(i, i + windowSize)
      val targetToken = tokens(i + windowSize)
      val inputEmbeddings = tokenizeAndEmbed(inputWindow, wordVectors)
      val positionalEmbeddings = computePositionalEmbedding(windowSize)
      val positionAwareEmbedding = inputEmbeddings.add(positionalEmbeddings)
      val targetEmbedding = tokenizeAndEmbed(Array(targetToken), wordVectors)

      val inputShape = positionAwareEmbedding.shape()
      val seqLength = if (inputShape.length == 2) inputShape(0).toInt else 0
      val input = if (seqLength > 1) {
        positionAwareEmbedding
          .reshape(1, seqLength, embeddingDim)
          .permute(0, 2, 1)
      } else {
        positionAwareEmbedding.reshape(1, embeddingDim, 1)
      }

      val targetShape = targetEmbedding.shape()
      val targetSeq = if (targetShape.length == 2) {
        val targetIndex = wordVectors.value.vocab().indexOf(targetToken)
        val target = Nd4j.zeros(1, numWords, windowSize)

        // Check if targetIndex is valid
        if (targetIndex != -1) {
          for (j <- 0 until windowSize) {
            // Set the target class for each position in the window
            target.putScalar(Array(0, targetIndex, j), 1.0)
          }
        }
        target
      } else {
        targetEmbedding.reshape(1, numWords, windowSize)
      }
      dataSet += (new DataSet(input, targetSeq))
    }
    dataSet.toList
  }

  /** Tokenizes the given sequence of tokens and embeds them using the given
    * word vectors model.
    *
    * @param tokens
    *   The sequence of tokens.
    * @param wordVectors
    *   The broadcasted word vectors model.
    * @return
    *   The embedded tokens.
    */
  private def tokenizeAndEmbed(
      tokens: Array[String],
      wordVectors: Broadcast[WordVectors]
  ) = {
    val embeddings = Nd4j.create(tokens.length, embeddingDim)
    for ((token, i) <- tokens.zipWithIndex) {
      val vector = wordVectors.value.getWordVector(token)
      if (vector != null) {
        embeddings.putRow(i, Nd4j.create(vector))
      } else {
        embeddings.putRow(
          i,
          Nd4j.zeros(embeddingDim)
        ) // handling out-of-vocabulary words
      }
    }
    embeddings
  }

  /** Computes the positional embeddings for the given window size.
    *
    * @param windowSize
    *   The size of the sliding window.
    * @return
    *   The positional embeddings.
    */
  def computePositionalEmbedding(windowSize: Int): INDArray = {
    val positionalEncoding = Nd4j.zeros(windowSize, embeddingDim)
    for (pos <- 0 until windowSize) {
      for (i <- 0 until embeddingDim by 2) {
        val angle = pos / Math.pow(10000, (2.0 * i)) / embeddingDim
        positionalEncoding.putScalar(Array(pos, i), Math.sin(angle))
//        check if next index exists before assigning cosine
        if (i + 1 < embeddingDim) {
          positionalEncoding.putScalar(Array(pos, i + 1), Math.cos(angle))
        }
      }
    }
    positionalEncoding
  }
}

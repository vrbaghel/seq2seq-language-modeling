package org.vinayakbaghel.app
package models

import vectors.WordVectorObject

import org.deeplearning4j.nn.conf.layers.{LSTM, RnnOutputLayer}
import org.deeplearning4j.nn.conf.{
  MultiLayerConfiguration,
  NeuralNetConfiguration
}
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork
import org.deeplearning4j.nn.weights.WeightInit
import org.deeplearning4j.util.ModelSerializer
import org.nd4j.linalg.activations.Activation
import org.nd4j.linalg.factory.Nd4j
import org.nd4j.linalg.learning.config.Adam
import org.nd4j.linalg.lossfunctions.LossFunctions.LossFunction

/**
  * A class to create and load a transformer model.
  *
  * The model is a multi-layer network with 2 LSTMs and an RNN output layer.
  * The input dimension is the embedding dimension.
  * The number of hidden units is fixed at 128.
  * The output dimension is the number of words in the vocabulary.
  */
object TransformerModel {
  /**
    * Load a pre-trained model from the given path.
    *
    * @param path The path to the pre-trained model.
    * @return The loaded model.
    */
  def loadPretrainedModel(path: String): MultiLayerNetwork = {
    ModelSerializer.restoreMultiLayerNetwork(path)
  }

  /**
    * Create a new transformer model with the given parameters.
    *
    * @param embeddingDim The dimension of the input embeddings.
    * @param hiddenSize   The number of hidden units in the LSTMs.
    * @param numClasses   The number of words in the vocabulary.
    * @return The created model.
    */
  def createModel(
      embeddingDim: Int,
      hiddenSize: Int,
      numClasses: Int
  ): MultiLayerNetwork = {
    // configuration of the network
    val conf: MultiLayerConfiguration = new NeuralNetConfiguration.Builder()
      .seed(110998)
      .weightInit(WeightInit.XAVIER)
      .updater(new Adam(0.001))
      .list()
      .layer(
        0,
        new LSTM.Builder()
          .nIn(embeddingDim)
          .nOut(hiddenSize)
          .activation(Activation.TANH)
          .build()
      )
      .layer(
        1,
        new LSTM.Builder()
          .nIn(hiddenSize)
          .nOut(hiddenSize)
          .activation(Activation.TANH)
          .build()
      )
      .layer(
        2,
        new RnnOutputLayer.Builder(LossFunction.MCXENT)
          .nIn(hiddenSize)
          .nOut(numClasses)
          .activation(Activation.SOFTMAX)
          .build()
      )
      .build()

    val model: MultiLayerNetwork = new MultiLayerNetwork(conf)
    model.init()
    model
  }

  /**
    * Tokenize the given text and embed it using the given word vectors model.
    *
    * @param seedText      The text to tokenize.
    * @param embeddingDim  The dimension of the input embeddings.
    * @return The embedded text.
    */
  private def tokenize(seedText: String, embeddingDim: Int) = {
    val tokens = seedText.split(" ")
    val embeddings = Nd4j.create(tokens.length, embeddingDim)
    for ((token, i) <- tokens.zipWithIndex) {
      val vector = WordVectorObject.getInstance.getWordVector(token)
      if (vector != null) {
        embeddings.putRow(i, Nd4j.create(vector))
      } else {
        embeddings.putRow(
          i,
          Nd4j.zeros(embeddingDim)
        ) // handling out-of-vocabulary words
      }
    }
    embeddings.reshape(1, tokens.length, embeddingDim).permute(0, 2, 1)
  }

  /**
    * Convert the given index to the corresponding word.
    *
    * @param index The index of the word.
    * @return The word at the given index.
    */
  def convertIndexToWord(index: Int) = {
    WordVectorObject.getInstance.vocab().wordAtIndex(index)
  }

  /**
    * Generate the next word given the context.
    *
    * @param context   The context to generate the next word from.
    * @param model     The model to use for generation.
    * @param embeddingDim The dimension of the input embeddings.
    * @return The next word.
    */
  private def generateNextWord(
      context: String,
      model: MultiLayerNetwork,
      embeddingDim: Int
  ): String = {
    val contextEmbedding = tokenize(context, embeddingDim)

    val output = model.output(contextEmbedding)
    val predictedWordIndex = Nd4j.argMax(output, 1).getInt(0)

    val nextWOrd = convertIndexToWord(predictedWordIndex)
    nextWOrd
  }

  /**
    * Generate a sentence given the seed text.
    *
    * @param seedText      The seed text to generate the sentence from.
    * @param model         The model to use for generation.
    * @param embeddingDim  The dimension of the input embeddings.
    * @param maxWords      The maximum number of words to generate.
    * @return The generated sentence.
    */
  def generateSentence(
      seedText: String,
      model: MultiLayerNetwork,
      embeddingDim: Int,
      maxWords: Int
  ): String = {
    val generatedText = new StringBuilder(seedText)
    var context = seedText

    for (_ <- 0 until maxWords) {
      val nextWord = generateNextWord(context, model, embeddingDim)
      generatedText.append(" ").append(nextWord)
      context = generatedText.toString()
    }

    generatedText.toString()
  }
}


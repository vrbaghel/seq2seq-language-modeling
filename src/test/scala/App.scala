import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers
import org.vinayakbaghel.app.slidingwindow.SlidingWindow
import org.vinayakbaghel.app.Driver
import org.vinayakbaghel.app.models.TransformerModel
import org.deeplearning4j.models.embeddings.wordvectors.WordVectors
import org.vinayakbaghel.app.vectors.WordVectorObject
import org.vinayakbaghel.app.config.AppConfig

class AppTest extends AnyFlatSpec with Matchers {

  /** Test the `convertIndexToWord` method of the `TransformerModel` object.
    */
  "convertIndexToWord" should "return the correct result for a given input" in {
    // Initialize the WordVectorObject
    WordVectorObject.init()
    // Test the method
    val input = 2010 // Input
    val expectedOutput =
      "virtually" // Expected output i.e word at index 2010 in the vocabulary
    val output = TransformerModel.convertIndexToWord(input)
    output shouldEqual expectedOutput
  }

  /** Test the `getEmbeddingDim` method of the `WordVectorObject` object.
    *
    * The test will check if the method returns the correct embedding dimensions
    * of the trained wordvector model The test will pass if the output of the
    * method equals to the expected output.
    */
  "getEmbeddingDim" should "return the correct result for a given input" in {
    // Initialize the WordVectorObject
    WordVectorObject.init()
    // Set the expected output
    val expectedOutput =
      5 // number of dimensions for the trained wordvector model
    // Get the output from the method
    val output = WordVectorObject.getEmbeddingDim()
    // Check if the output equals to the expected output
    output shouldEqual expectedOutput
  }

  "generateSentence" should "return the correct result for a given input" in {
    WordVectorObject.init()
    // Load the trained model
    val trainedModel =
      TransformerModel.loadPretrainedModel(AppConfig.llmModelPath)
    // Set the seed text
    val seedText = "I am"
    // Set the embedding dimension
    val embeddingDim = 5
    // Set the maximum number of words
    val maxWords = 2

    // Generate the sentence
    val generatedSentence = TransformerModel.generateSentence(
      seedText,
      model = trainedModel,
      embeddingDim,
      maxWords
    )
    // Set the expected output
    val expectedOutput = "I am your your"
    // Check if the output equals to the expected output
    generatedSentence shouldEqual expectedOutput
  }

  /**
    * Test that the generated positional encoding is correct.
    *
    * The test will check if the generated positional encoding matrix has the
    * correct number of rows and columns.
    */
  "computePositionalEncoding" should "generate correct positional encoding" in {
    val windowSize = 4
    val embeddingDim = 8
    val sw = new SlidingWindow(embeddingDim)
    val output = sw.computePositionalEmbedding(windowSize)
    // Check if the output has the correct number of rows
    output.rows() should be(windowSize)
    // Check if the output has the correct number of columns
    output.columns() should be(embeddingDim)
  }

  /**
    * Test that the created model has the correct layers.
    *
    * The test will create a model with the given parameters and check if the
    * layers of the model are correct.
    */
  "The generated model" should "have the correct layers" in {
    WordVectorObject.init()
    val wordVectors = WordVectorObject.getInstance
    val model = TransformerModel.createModel(
      50, // embedding dimension
      128, // hidden units
      wordVectors.vocab().numWords() // vocabulary size
    )

    // Check the type of the layers
    model.getLayer(0).getConfig.getClass.getSimpleName shouldEqual "LSTM"
    model.getLayer(1).getConfig.getClass.getSimpleName shouldEqual "LSTM"
    model.getLayer(2).getConfig.getClass.getSimpleName shouldEqual "RnnOutputLayer"
  }
}

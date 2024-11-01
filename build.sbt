ThisBuild / version := "0.1.0-SNAPSHOT"

ThisBuild / scalaVersion := "2.12.19"

lazy val root = (project in file("."))
  .settings(
    name := "cs441_hw2",
    idePackagePrefix := Some("org.vinayakbaghel.app")
    // assembly / logLevel := Level.Debug
  )

libraryDependencies ++= Seq(
  "org.nd4j" % "nd4j-native" % "1.0.0-M2.1",
  "org.nd4j" % "nd4j-native-platform" % "1.0.0-M2.1",
  "org.deeplearning4j" % "deeplearning4j-core" % "1.0.0-M2.1",
  "org.deeplearning4j" % "deeplearning4j-nlp" % "1.0.0-M2.1",
  "org.deeplearning4j" %% "dl4j-spark" % "1.0.0-M2.1",
  "com.typesafe" % "config" % "1.4.3",
  "org.apache.spark" %% "spark-core" % "3.5.1",
  "org.apache.spark" %% "spark-mllib" % "3.5.1",
  "org.apache.hadoop" % "hadoop-common" % "3.4.0",
  // "org.apache.hadoop" % "hadoop-aws" % "3.4.0",
  "org.slf4j" % "slf4j-simple" % "2.0.13",
  // "com.amazonaws" % "aws-java-sdk-bundle" % "1.12.765",
  "org.scalatest" %% "scalatest" % "3.3.0-SNAP4" % Test
)

assembly / assemblyMergeStrategy := {
  case PathList("META-INF", "services", xs @ _*) => MergeStrategy.concat
  case PathList("META-INF", xs @ _*) => MergeStrategy.discard // Still discard non-service META-INF files
  case PathList("reference.conf") => MergeStrategy.concat      // Concat all reference.conf files
  case PathList("application.conf") => MergeStrategy.concat    // Concat all application.conf files
  case x => MergeStrategy.first                                // Default: pick the first file for other cases
}
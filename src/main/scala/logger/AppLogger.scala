package org.vinayakbaghel.app
package logger

import org.slf4j.{LoggerFactory, Logger}

/**
  * A singleton object to hold the logger instance.
  * The logger instance is lazily initialized when the [[init]] method is called.
  */
object AppLogger {
  private var loggerInstance: Logger = _

  /**
    * Initialize the logger instance.
    * This method is idempotent and can be called multiple times without any issues.
    */
  def init(): Unit = {
    // Create the logger instance if it doesn't already exist
    if (loggerInstance == null) {
      loggerInstance = LoggerFactory.getLogger(getClass)
    }
  }

  /**
    * Get the logger instance.
    * If the logger instance has not been initialized, this method will throw an
    * [[IllegalStateException]].
    *
    * @return The logger instance.
    */
  def logger: Logger = {
    if (loggerInstance == null) {
      throw new IllegalStateException("Logger instance not initialized")
    }
    loggerInstance
  }
}


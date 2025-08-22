#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import logging
import sys
import os

class SafeUnicodeHandler(logging.StreamHandler):
    """A logging handler that safely handles Unicode characters on Windows."""
    
    def emit(self, record):
        try:
            msg = self.format(record)
            # Try to encode to the console's encoding, replacing problematic characters
            if hasattr(self.stream, 'encoding') and self.stream.encoding:
                # Use the stream's encoding with error handling
                safe_msg = msg.encode(self.stream.encoding, errors='replace').decode(self.stream.encoding)
            else:
                # Fallback: replace any characters that can't be encoded
                safe_msg = msg.encode('ascii', errors='replace').decode('ascii')
            
            self.stream.write(safe_msg + self.terminator)
            self.flush()
        except Exception:
            self.handleError(record)

def setup_safe_logging():
    """Setup logging that safely handles Chinese characters on Windows."""
    
    # Remove existing handlers
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Create console handler with safe Unicode handling
    console_handler = SafeUnicodeHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(formatter)
    
    # Add handler to root logger
    root_logger.addHandler(console_handler)
    root_logger.setLevel(logging.INFO)
    
    # Also add file handler if logs directory exists
    if os.path.exists('logs'):
        file_handler = logging.FileHandler('logs/app.log', encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

def safe_log_chinese(logger, level, msg):
    """Safely log messages containing Chinese characters."""
    try:
        # Try normal logging first
        getattr(logger, level)(msg)
    except UnicodeEncodeError:
        # If that fails, log a safe version
        safe_msg = msg.encode('ascii', errors='replace').decode('ascii')
        getattr(logger, level)(f"[Message with Chinese characters]: {safe_msg}")

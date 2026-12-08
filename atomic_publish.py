"""Publish a pointer, tolerating brief Windows reader locks."""
import os
import time


def replace_pointer(source, destination):
    for attempt in range(20):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.01)



def read_pointer(path):
    for attempt in range(20):
        try:
            return path.read_text()
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.01)

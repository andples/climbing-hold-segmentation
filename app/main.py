from config import *
from ultralytics import YOLO
from predict import predict_1
from train import train_1

import os

def main():
    end = False
    while not end:
        uinp = int(input("What would you like to do (1: Train, 2: Predict): "))
        match uinp:
            case 1:
                train_1()
            case 2:
                predict_1(True, True)
            

main()
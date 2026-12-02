# ALDRA Model Module
# Placeholder for MLP and Logistic Regression models


import torch 
import torch.nn as nn

from sklearn.linear_model import LogisticRegression

from config import (
    RANDOM_SEED,
    LOGISTIC_REGRESSION_C,
    LOGISTIC_REGRESSION_MAX_ITER,
    MLP_INPUT_SIZE,
    MLP_HIDDEN_SIZE_1,
    MLP_HIDDEN_SIZE_2,
    MLP_OUTPUT_SIZE,
    MLP_PARAMETER_COUNT
)


# ------------------------------------------------------------
# 1. LOGISTIC REGRESSION - BASELINE MODEL
# ------------------------------------------------------------

def create_logistic_regression():
    
    MODEL=LogisticRegression(
        C=LOGISTIC_REGRESSION_C,
        max_iter=LOGISTIC_REGRESSION_MAX_ITER,
        random_state=RANDOM_SEED
    )

    return MODEL


# ------------------------------------------------------------
# 2. MLP - PRIMARY MODEL
# ------------------------------------------------------------

class ALDRAMLP(nn.Module):

    def __init__(self):

        super().__init__()

        self.NETWORK=nn.Sequential(
            
            nn.Linear(
                MLP_INPUT_SIZE,
                MLP_HIDDEN_SIZE_1
            ),

            nn.ReLU(),

            nn.Linear(
                MLP_HIDDEN_SIZE_1,
                MLP_HIDDEN_SIZE_2
            ),

            nn.ReLU(),

            nn.Linear(
                MLP_HIDDEN_SIZE_2,
                MLP_OUTPUT_SIZE
            )
            )
    
    def forward(self, FEATURES):
        
        OUTPUT=self.NETWORK(FEATURES)

        return OUTPUT


# ------------------------------------------------------------
# 3. CREATE MLP MODEL
# ------------------------------------------------------------

def create_mlp():
    
    MODEL=ALDRAMLP()
    
    return MODEL


# ------------------------------------------------------------
# 4. COUNT TRAINABLE PARAMETERS
# ------------------------------------------------------------

def count_trainable_parameters(MODEL):

    PARAMETERS=sum(
        PARAM.numel()
        for PARAM in MODEL.parameters()
        if PARAM.requires_grad
    )

    return PARAMETERS


# ------------------------------------------------------------
# 5. VERIFY MLP ARCHITECTURE
# ------------------------------------------------------------

def verify_mlp_architecture(MODEL):
    ACTUAL_PARAMETERS=count_trainable_parameters(MODEL)

    if ACTUAL_PARAMETERS != MLP_PARAMETER_COUNT:
        raise ValueError(
            f"Parameter count mismatch. \n Expected: {MLP_PARAMETER_COUNT}, Actual: {ACTUAL_PARAMETERS}"
        )
    
    return True

#This file is to produce the logistic regression model for calibrating the classifier outputs. We use a logistic regression
#model with a transformation of the classifier outputs via the logit transformation in order to transform the domain of the
#classifier probabilites from [0,1] to the real numbers (-inf,+inf)
import numpy as np
import pickle
from sklearn.linear_model import LogisticRegression
from produce_calibration_data import *

def produce_calibration_data_with_variables():

    range_scalar = 2.
    smooth_scalar = 1.99
    number_of_reps = 10
    n = 20
    number_of_parameters = 1000
    number_of_masks = 50
    cell_size = .1
    number_of_evaluation_reps = 5
    number_of_evaluation_parameters = 500
    classifier_name = "classifier_dropout_rebalanced_parameters_rebalanced_masked_not_boundary_log_lr_0005_param_3000_masks_50_nrep_10_range_2_epochs_10_draws_5"
    device = "cuda:0"
    image_folder = str(n) + "_by_" + str(n)
    version_type = "model1"
    train_and_eval_data = get_calibration_training_and_evaluation_data(range_scalar, smooth_scalar, number_of_reps, n, number_of_parameters, cell_size,
                                                 number_of_masks, number_of_evaluation_reps, number_of_evaluation_parameters,
                                                 classifier_name, device, image_folder, version_type)
    
    return train_and_eval_data

def logit_transformation(predicted_labels):

    logit_labels = np.log(predicted_labels/(1-predicted_labels))
    return logit_labels


def process_logits(logits):
    
    logits[logits == np.inf] = np.amax(logits[logits != np.inf])
    logits[logits == np.nan] = np.amax(logits[logits != np.inf])
    logits[logits == -1*np.inf] = np.amin(logits[logits != -1*np.inf])
    return logits

def logistic_regression_model(train_and_eval_data, n, version_type):

    image_name = str(n) + "_by_" + str(n)
    train_classes = train_and_eval_data[0]
    train_predicted_probabilities = train_and_eval_data[1]
    eval_classes = train_and_eval_data[3]
    eval_predicted_probabilities = train_and_eval_data[4]
    eval_predicted_classes = train_and_eval_data[5]
    train_logits = logit_transformation(train_predicted_probabilities)
    eval_logits = logit_transformation(eval_predicted_probabilities)
    train_logits = process_logits(train_logits)
    eval_logits = process_logits(eval_logits)
    logistic_regression_model = LogisticRegression(random_state=0, 
                                                   class_weight='balanced').fit(train_logits, train_classes)
    eval_calibrated_probabilities = logistic_regression_model.predict_proba(eval_logits)
    eval_calibrated_classes = logistic_regression_model.predict(eval_logits)
    logistic_regression_filename = ("models/one_tenth/" + image_name + "/"
                                + version_type + "/logistic_regression_model_wtih_logit_transformation.pkl")
    print(eval_calibrated_probabilities)
    print(eval_calibrated_classes)
    with open(logistic_regression_filename, "wb") as file:
        pickle.dump(logistic_regression_model, file)

    np.save("models/one_tenth/" + image_name + "/"
            + version_type + "/logistic_regression_evaluation_true_classes.npy", eval_classes)
    np.save("models/one_tenth/" + image_name + "/"
            + version_type + "/logistic_regression_evaluation_precalibrated_classes.npy", eval_predicted_classes)
    np.save("models/one_tenth/" + image_name + "/"
            + version_type + "/logistic_regression_evaluation_precalibrated_probabilities.npy", eval_predicted_probabilities)
    np.save("models/one_tenth/" + image_name + "/"
            + version_type + "/logistic_regression_evaluation_calibrated_classes.npy", eval_calibrated_classes)
    np.save("models/one_tenth/" + image_name + "/"
            + version_type + "/logistic_regression_evaluation_calibrated_probabilities.npy", eval_calibrated_probabilities)
    
    

def produce_logistic_regression_model_with_variables():

    n = 20
    version_type = "model1"
    train_and_eval_data = produce_calibration_data_with_variables()
    logistic_regression_model(train_and_eval_data, n, version_type)


produce_logistic_regression_model_with_variables()
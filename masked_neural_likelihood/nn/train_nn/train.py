import torch
from losses import *
from torch_nn_architecture import *
import sys
from generate_masked_images_on_the_fly import *
from train_fucntions import *

#original 1000, 50, 10
range_scalar = 2
smooth_scalar = 2
#number_of_reps = 10
number_of_reps = 2
number_of_evaluation_reps = 1
n = 20
number_of_masks = 50
#number_of_parameters = 1000
number_of_parameters = 50
number_of_evaluation_parameters = 40
batch_size = 50
eval_batch_size = 50
cell_size = .1
device = "cuda:0"
classifier = Net()
initial_learning_rate = .0005
beta1 = .9
beta2 = .999
epsilon = 1e-8
weight_decay = 0
num_epochs = 10
data_draws = 5
epochs_per_drawn_data = 10
parameter_dim = 2
classifier_path = "models/one_tenth/20_by_20/model3/classifier_dropout_masked_negative_50_rotated_masks_rebalanced_parameters_rebalanced_masked_not_boundary_log_lr_0005_param_3000_masks_50_nrep_10_range_2_epochs_10_draws_" + str(data_draws) + ".pth"
loss_path = "models/one_tenth/20_by_20/model3/loss.png"
optimizer = torch.optim.Adam(classifier.parameters(), lr=initial_learning_rate)
state = dict(optimizer=optimizer, loss_function = torch.nn.functional.binary_cross_entropy,
             classifier = classifier, step=0)
eval_losses = []
train_losses = []
eval_train_losses = []

def train():

    for data_draw in range(0, data_draws):
        print(data_draw)
        train_dataloader, eval_dataloader = get_training_and_evaluation_data(range_scalar, smooth_scalar,
                                                                            number_of_reps, n, number_of_parameters,
                                                                            cell_size, number_of_masks,
                                                                            number_of_evaluation_reps,
                                                                            number_of_evaluation_parameters,
                                                                            batch_size, eval_batch_size)   
            
            
        for epoch in range(0, epochs_per_drawn_data):
            state["lr"] = learning_rate_schedule(initial_learning_rate, epoch)
            #want to iterate over the same masks and images for each epoch (taking epectation with respect to p(X,M)=p(X)p(M))
            train_losses_per_epoch = []
            eval_losses_per_epoch = []
            train_iterator = iter(train_dataloader)
            eval_iterator = iter(eval_dataloader)
            #train for this epoch, then do eval
            while True:
                try:
                    batch = next(train_iterator)
                    loss = train_step_fn(state, batch)
                    train_losses_per_epoch.append(float(loss))
                except StopIteration:
                    train_losses.append((sum(train_losses_per_epoch)/len(train_losses_per_epoch)))
                    break

            while True:
                try:
                    batch = next(eval_iterator)
                    eval_loss = eval_step_fn(state, batch)
                    eval_losses_per_epoch.append(float(eval_loss))
                    evaluate_nl_surface_with_eval_data(batch, state, n)
                except StopIteration:
                    eval_losses.append((sum(eval_losses_per_epoch)/len(eval_losses_per_epoch)))
                    print(eval_losses[-1])
                    break

    torch.save(classifier.state_dict(), classifier_path)
    epochs_and_draws = [i for i in range(0, len(train_losses))]
    visualize_loss(epochs_and_draws, train_losses, eval_losses, loss_path)


def sparse_train(p):

    for data_draw in range(0, data_draws):
        print(data_draw)
        train_dataloader, eval_dataloader = get_sparse_training_and_evaluation_data(range_scalar, smooth_scalar,
                                                                            number_of_reps, n, number_of_parameters,
                                                                            cell_size, number_of_masks,
                                                                            number_of_evaluation_reps,
                                                                            number_of_evaluation_parameters,
                                                                            batch_size, eval_batch_size, p)   
            
            
        for epoch in range(0, epochs_per_drawn_data):
            state["lr"] = learning_rate_schedule(initial_learning_rate, epoch)
            #want to iterate over the same masks and images for each epoch (taking epectation with respect to p(X,M)=p(X)p(M))
            train_losses_per_epoch = []
            eval_losses_per_epoch = []
            train_iterator = iter(train_dataloader)
            eval_iterator = iter(eval_dataloader)
            #train for this epoch, then do eval
            while True:
                try:
                    batch = next(train_iterator)
                    loss = train_step_fn(state, batch)
                    train_losses_per_epoch.append(float(loss))
                except StopIteration:
                    train_losses.append((sum(train_losses_per_epoch)/len(train_losses_per_epoch)))
                    break

            while True:
                try:
                    batch = next(eval_iterator)
                    eval_loss = eval_step_fn(state, batch)
                    eval_losses_per_epoch.append(float(eval_loss))
                    evaluate_nl_surface_with_eval_data(batch, state, n)
                except StopIteration:
                    eval_losses.append((sum(eval_losses_per_epoch)/len(eval_losses_per_epoch)))
                    print(eval_losses[-1])
                    break

    torch.save(classifier.state_dict(), classifier_path)
    epochs_and_draws = [i for i in range(0, len(train_losses))]
    visualize_loss(epochs_and_draws, train_losses, eval_losses, loss_path)

p = .05
sparse_train(p)
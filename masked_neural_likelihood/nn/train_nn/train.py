import torch
from losses import *
from torch_nn_architecture import *
import sys
from generate_boundary_images_on_the_fly import *


range_scalar = 6
smooth_scalar = 2
number_of_reps = 10
number_of_evaluation_reps = 1
n = 15
number_of_masks = 3451
number_of_parameters = 5
number_of_evaluation_parameters = 5
batch_size = 10
eval_batch_size = 5
cell_size = .1
device = "cuda:0"
classifier = (Net()).to(device)
initial_learning_rate = 2e-4
beta1 = .9
beta2 = .999
epsilon = 1e-8
weight_decay = 0
num_epochs = 10
data_draws = 10
epochs_per_drawn_data = 10


optimizer = torch.optim.Adam(classifier.parameters(), lr=initial_learning_rate)
state = dict(optimizer=optimizer, loss_function = torch.nn.functional.binary_cross_entropy,
             classifier = classifier, step=0)
eval_losses = []
train_losses = []
eval_train_losses = []

for data_draw in range(0, data_draws):
    print(data_draw)
    train_dataloader, eval_dataloader, eval_train_dataloader = get_training_and_evaluation_data(range_scalar, smooth_scalar,
                                                                                                number_of_reps, n,
                                                                                                number_of_parameters,
                                                                                                cell_size, number_of_masks,
                                                                                                number_of_evaluation_reps,
                                                                                                number_of_evaluation_parameters,
                                                                                                batch_size, eval_batch_size)   
        
        
    for epoch in range(0, epochs_per_drawn_data):
        #want to iterate over the same masks and images for each epoch (taking epectation with respect to p(X,M)=p(X)p(M))
        train_losses_per_epoch = []
        eval_losses_per_epoch = []
        train_iterator = iter(train_dataloader)
        eval_iterator = iter(eval_dataloader)
        #train for this epoch, then do eval
        while True:
            try:
                batch = losses.get_next_batch(train_iterator)
                loss = losses.train_step_fn(state, batch)
                train_losses_per_epoch.append(float(loss))
            except StopIteration:
                train_losses.append((sum(train_losses_per_epoch)/len(train_losses_per_epoch)))
                break

        while True:
            try:
                batch = losses.get_next_batch(eval_iterator)
                eval_loss = losses.eval_step_fn(state, batch)
                eval_losses_per_epoch.append(float(eval_loss))
            except StopIteration:
                eval_losses.append((sum(eval_losses_per_epoch)/len(eval_losses_per_epoch)))
                print(eval_losses[-1])
                break

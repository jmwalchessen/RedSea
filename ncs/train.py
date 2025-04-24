import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from data_generation_on_the_fly import *
from models.ema import ExponentialMovingAverage
from models.ncsnpp import *
import losses as losses
import sde_lib
from configs.vp import ncsnpp_config as vp_ncsnpp_config
import matplotlib.pyplot as plt
from evaluation import helper_functions
from mpl_toolkits.axes_grid1 import ImageGrid
import subprocess


def visualize_loss(epochs_and_draws, train_losses, eval_losses, figname):

    fig, ax = plt.subplots(figsize = (5,5))
    ax.plot(epochs_and_draws, train_losses, label = 'Train Loss')
    ax.plot(epochs_and_draws, eval_losses, label = 'Eval Loss')
    ax.set_xlabel('Epochs')
    ax.set_ylabel('Loss')
    ax.legend()
    plt.savefig(figname)

def generate_brown_resnick_process(range_value, smooth_value, seed_value, number_of_replicates, n, increment):

    subprocess.run(["Rscript", "evaluation_brown_resnick_data_generation.R", str(range_value),
                    str(smooth_value), str(number_of_replicates), str(seed_value), str(n**2), str(increment)],
                    check = True, capture_output = True, text = False)
    images = np.load("eval_temporary_brown_resnick_images.npy")
    os.remove("eval_temporary_brown_resnick_images.npy")
    images = images.reshape((number_of_replicates,1,n,n))
    return images


def plot_original_and_diffusion_images(ref_image, mask, diffusion_images, vmin, vmax, figname, n, range_value, smooth_value):

    fig = plt.figure(figsize=(10, 10))

    grid = ImageGrid(fig, 111,          # as in plt.subplot(111)
                    nrows_ncols=(2,2),
                    axes_pad=0.35,
                    share_all=False,
                    cbar_location="right",
                    cbar_mode="single",
                    cbar_size="7%",
                    cbar_pad=0.15,
                    label_mode = "L"
                    )

    for i,ax in enumerate(grid):

        if(i == 0):
            im = ax.imshow(ref_image.reshape((n,n)), vmin = vmin, vmax = vmax)
        elif(i == 1):
            ax.imshow(ref_image.reshape((n,n)), alpha = mask.float().detach().cpu().numpy().reshape((n,n)),
             vmin = vmin, vmax = vmax)
        else:
            ax.imshow(diffusion_images[(i-2),:,:,:].detach().cpu().numpy().reshape((n,n)), vmin = vmin, vmax = vmax)

    cbar = grid.cbar_axes[0].colorbar(im)
    plt.title("range " + str(range_value) + " smooth " + str(smooth_value))
    plt.tight_layout()
    plt.savefig(figname)



def evaluate_diffusion(score_model, sde, process_type, range_value, smooth_value, p, folder_name,
                       vmin, vmax, figname):

    padded_n = 24
    increment = .1
    n = 20
    num_samples = 2
    device = "cuda:0"
    mask = (torch.bernoulli(p*torch.ones((1,1,n,n))))
    mask = (torch.nn.functional.pad(mask, (2,2,2,2))).to(device)
    number_of_replicates = 32
    seed_value = int(np.random.randint(0, 1000000))
    ref_img = np.log(generate_brown_resnick_process(range_value, smooth_value, seed_value, number_of_replicates, padded_n, increment))
    ref_img = ref_img[0:1,:,:,:]
    
    score_model.eval()
    y = ((torch.mul(mask, (torch.from_numpy(ref_img)).to(device))).to(device)).float()
    diffusion_images = helper_functions.posterior_sample_with_p_mean_variance_via_mask(sde, score_model, device, mask,
                                                   y, padded_n, num_samples, range_value, smooth_value)

    if(os.path.exists(os.path.join(os.getcwd(), folder_name)) == False):
        os.mkdir(os.path.join(os.getcwd(), folder_name))

    figname = folder_name + "/" + figname
    plot_original_and_diffusion_images(ref_img, mask, diffusion_images, vmin, vmax, figname, padded_n, range_value, smooth_value)

def train(config, data_draws, epochs_per_drawn_data,
                             number_of_percentages, range_boundary_start, range_boundary_end,
                             smooth_boundary_start, smooth_boundary_end, number_of_random_replicates,
                             number_of_evaluation_random_replicates, number_of_masks_per_image,
                             number_of_evaluation_masks_per_image, number_of_parameters,
                             number_of_evaluation_parameters, 
                             batch_size, percentage_start, percentage_end,
                             eval_batch_size, score_model_path, loss_path, spatial_process_type, folder_name, eval_p,
                             eval_range_value, eval_smooth_value):    
    # Initialize model.
    #score_model = mutils.create_model(config)
    score_model = nn.DataParallel((NCSNpp(config)).to(config.device))
    ema = ExponentialMovingAverage(score_model.parameters(), decay=config.model.ema_rate)
    optimizer = losses.get_optimizer(config, score_model.parameters())
    state = dict(optimizer=optimizer, model=score_model, ema=ema, step=0)
    initial_step = int(state['step'])
    eval_losses = []
    train_losses = []
    
    # Setup SDEs
    if config.training.sde.lower() == 'vpsde':
        sde = sde_lib.VPSDE(beta_min=config.model.beta_min, beta_max=config.model.beta_max,
                            N=config.model.num_scales)
    #vesde 
    else:
        sde = sde_lib.VESDE(sigma_min=0.01, sigma_max=50, N = config.model.num_scales)
        sampling_eps = 1e-3

    # Build one-step training and evaluation functions
    optimize_fn = losses.optimization_manager(config)
    continuous = config.training.continuous
    reduce_mean = config.training.reduce_mean
    likelihood_weighting = config.training.likelihood_weighting
    train_step_fn = losses.get_step_fn(sde, train=True, optimize_fn=optimize_fn,
                                        reduce_mean=reduce_mean, continuous=continuous,
                                        likelihood_weighting=likelihood_weighting,
                                        masked = True)
    eval_step_fn = losses.get_step_fn(sde, train=False, optimize_fn=optimize_fn,
                                    reduce_mean=reduce_mean, continuous=continuous,
                                    likelihood_weighting=likelihood_weighting,
                                    masked = True)
    
    num_train_steps = config.training.n_iters
    for data_draw in range(0, data_draws):
        print("data draw")
        print(data_draw)

        train_dataloader, eval_dataloader = get_training_and_evaluation_data_with_padding(number_of_percentages, range_boundary_start, range_boundary_end,
                                                                                          smooth_boundary_start, smooth_boundary_end, number_of_random_replicates, 
                                                                                          number_of_evaluation_random_replicates, number_of_masks_per_image,
                                                                                          number_of_evaluation_masks_per_image, number_of_parameters,
                                                                                          number_of_evaluation_parameters, batch_size, eval_batch_size,
                                                                                          percentage_start, percentage_end)     
        
        
        for epoch in range(0, epochs_per_drawn_data):
            print("epoch")
            print(epoch)
            #want to iterate over the same masks and images for each epoch (taking epectation with respect to p(X,M)=p(X)p(M))
            train_losses_per_epoch = []
            eval_losses_per_epoch = []
            train_iterator = iter(train_dataloader)
            eval_iterator = iter(eval_dataloader)
            #train for this epoch, then do eval
            while True:
                try:
                    batch = get_next_batch(train_iterator, config)
                    loss = train_step_fn(state, batch)
                    train_losses_per_epoch.append(float(loss))
                except StopIteration:
                    train_losses.append((sum(train_losses_per_epoch)/len(train_losses_per_epoch)))
                    break

            while True:
                try:
                    batch = get_next_batch(eval_iterator, config)
                    eval_loss = eval_step_fn(state, batch)
                    eval_losses_per_epoch.append(float(eval_loss))
                except StopIteration:
                    eval_losses.append((sum(eval_losses_per_epoch)/len(eval_losses_per_epoch)))
                    print(eval_losses)
                    break

            figname = ("diffusion_images_data_draw_" + str(data_draw) + "_epoch_" + str(epoch) + ".png")
            vmin = -2
            vmax = 6
            evaluate_diffusion(score_model, sde, spatial_process_type, eval_range_values[epoch], eval_smooth_values[epoch],
                               eval_p, folder_name, vmin, vmax, figname)



    torch.save(score_model.state_dict(), score_model_path)
    epochs_and_draws = [i for i in range(0, len(train_losses))]
    visualize_loss(epochs_and_draws, train_losses, eval_losses, loss_path)

#for range start and range end .2 .85
#for smooth start and end 1.55 2.

vp_ncsnpp_configuration = vp_ncsnpp_config.get_config()
vpconfig = vp_ncsnpp_configuration


data_draws = 5
epochs_per_data_draws = 10
number_of_random_replicates = 32
number_of_evaluation_random_replicates = 32
number_of_masks_per_image = 200
number_of_evaluation_masks_per_image = 1
#smaller p means less ones which means more observed values
number_of_percentages = 5
eval_p = .05
percentage_start = .01
percentage_end = .1
batch_size = 512
eval_batch_size = 10
smooth_boundary_start = .9
smooth_boundary_end = 1.6
range_boundary_start = 1.4
range_boundary_end = 2.
eval_range_value = 1.75
eval_smooth_value = 1.25
smooth_boundary_start = .4
smooth_boundary_end = 1.1
range_boundary_start = .4
range_boundary_end = 1.1
eval_range_value = .75
eval_smooth_value = .75
number_of_parameters = 100
number_of_evaluation_parameters = 5
eval_parameters = produce_parameters_via_lhs_for_evaluation(epochs_per_data_draws, range_boundary_start, range_boundary_end,
                                                            smooth_boundary_end, smooth_boundary_end)
eval_range_values = eval_parameters[0]
eval_smooth_values = eval_parameters[1]
print(eval_smooth_values)
spatial_process_type = "brown"
score_model_path = "trained_score_models/vpsde/model9/model9_wo_l2_beta_min_max_01_20_01_10_smooth_.9_1.6_range_1.4_2._channel_mask.pth"
loss_path = "trained_score_models/vpsde/model9/model9_wo_l2_beta_min_max_01_20_01_10_smooth_.9_1.6_range_1.4_2._channel_mask_loss.png"
folder_name = "trained_score_models/vpsde/model9"
torch.cuda.empty_cache()
train(vpconfig, data_draws, epochs_per_data_draws,
                             number_of_percentages, range_boundary_start, range_boundary_end,
                             smooth_boundary_start, smooth_boundary_end, number_of_random_replicates,
                             number_of_evaluation_random_replicates, number_of_masks_per_image,
                             number_of_evaluation_masks_per_image, number_of_parameters,
                             number_of_evaluation_parameters, 
                             batch_size, percentage_start, percentage_end,
                             eval_batch_size, score_model_path, loss_path, spatial_process_type, folder_name, eval_p,
                             eval_range_values, eval_smooth_values)

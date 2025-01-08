import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
import warnings
from gpytorch.utils.warnings import GPInputWarning
import torch.nn as nn


def plot_prediction_performance_multi_target(
    model, 
    input_tensor, 
    target_tensor, 
    iteration, 
    target,  # Can be a single target (str) or list of targets
    target_normalization,  # Tuple: (target_data_mean, target_data_std)
    test=True
):
    """
    Handles both single and multi-target cases dynamically.
    """
    # Unpack target normalization
    target_data_mean, target_data_std = target_normalization

    model.eval()
    with torch.no_grad():
        predictions = model(input_tensor).numpy()  # Forward pass through the model

    # Determine whether we're handling single or multiple targets
    if isinstance(target, list):  # Multi-target case
        for i, target_name in enumerate(target):
            # Extract specific target predictions and corresponding true values
            target_predictions = predictions[:, i]
            target_true = target_tensor[:, i]

            # Pass the target-specific data to the plotting function
            plot_single_target_performance(
                target_name, target_predictions, target_true, iteration, 
                (target_data_mean[i], target_data_std[i]), test
            )
    else:  # Single-target case
        target_name = target
        target_predictions = predictions
        target_true = target_tensor

        # Pass the single-target data to the plotting function
        plot_single_target_performance(
            target_name, target_predictions, target_true, iteration, 
            (target_data_mean, target_data_std), test
        )


def plot_single_target_performance(
    target, predictions, targets, iteration, target_normalization, test=True
):
    """
    Helper function to plot and save performance for a single target.
    """
    mean, std = target_normalization  # Extract mean and std for the target

    # Denormalize the target tensor and the predictions
    targets = targets.numpy() * std.numpy() + mean.numpy()
    predictions = predictions * std.numpy() + mean.numpy()

    # Initialize plot
    f, ax = plt.subplots(1, 1)
    mgr = plt.get_current_fig_manager()
    mgr.resize(720, 720)

    # Set the title
    ax.set_title(f'Model Performance Snapshot Test Data - Iteration: {iteration}') if test else ax.set_title(f'Model Performance Snapshot Training Data - Iteration: {iteration}')

    # Set the labels
    ax.set_xlabel(f'{target} Targets')
    ax.set_ylabel(f'{target} Predictions')

    # Set axis limits to min and max values of the targets + 10% (rounded to nearest 0.1)
    y_min = np.floor((np.min(targets) * 0.9) * 10) / 10
    y_max = np.ceil((np.max(targets) * 1.1) * 10) / 10
    ax.set_xlim([y_min, y_max])
    ax.set_ylim([y_min, y_max])

    # Set the aspect ratio to be equal
    ax.grid(True, zorder=1)

    # Plot the diagonal line
    ax.plot([y_min, y_max], [y_min, y_max], 'k--', lw=2)

    # Plot target vs. predictions
    ax.plot(targets, predictions, 'o', label='Training Data', color='blue')

    # Compute the RMS error, R2 score, max error
    rms_error = np.sqrt(np.mean((targets - predictions) ** 2))
    r2_score = np.corrcoef(targets.flatten(), predictions.flatten())[0, 1] ** 2
    max_error = np.max(np.abs(targets - predictions))

    # Add text to the plot
    ax.text(
        0.05, 0.95, 
        f'RMS Error: {rms_error:.4f}\nMax Error: {max_error:.4f}\nR2 Score: {r2_score:.4f}', 
        horizontalalignment='left', 
        verticalalignment='top', 
        transform=ax.transAxes, 
        fontsize=10,
        bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=3.0)  # Add background color
    )

    # Save the figure to the model performance snapshots folder
    path = 'model_performance_snapshots/test' if test else 'model_performance_snapshots/train'
    target_path = os.path.join(path, target)
    os.makedirs(target_path, exist_ok=True)
    plt.savefig(f'{target_path}/model_performance_snapshot_{iteration}.png', dpi=300, bbox_inches='tight')

    plt.close()


# Plot the model performance
def plot_prediction_performance(model, input_tensor, target_tensor, iteration, target="voltage", target_normalization=(0, 1), test=True):

    # Evaluate the model on the training data
    model.eval()
    with torch.no_grad():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", GPInputWarning)
            # predictions = likelihood(model(input_tensor)).mean.numpy()
            predictions = model(input_tensor) #pass forward through model to get predictions
            predictions = predictions.numpy() # convert predictions to NumPy if needed

    # Denormalize the target tensor and the predictions
    targets = target_tensor.numpy() * target_normalization[1].numpy() + target_normalization[0].numpy()
    predictions = predictions * target_normalization[1].numpy() + target_normalization[0].numpy()

    # Initialize plot
    f, ax = plt.subplots(1, 1)
    mgr = plt.get_current_fig_manager()
    mgr.resize(720, 720)

    # Set the title
    ax.set_title(f'Model Performance Snapshot Test Data - Iteration: {iteration}') if test else ax.set_title(f'Model Performance Snapshot Training Data - Iteration: {iteration}')

    # Set the labels
    ax.set_xlabel(f'{target} Targets')
    ax.set_ylabel(f'{target} Predictions')

    # Set axis limits to min and max values of the targets + 10% (rounded to nearest 0.1)
    y_min = np.floor((np.min(targets) * 0.9) * 10) / 10
    y_max = np.ceil((np.max(targets) * 1.1) * 10) / 10
    ax.set_xlim([y_min, y_max])
    ax.set_ylim([y_min, y_max])

    # Set the aspect ratio to be equal
    # ax.set_aspect('equal', adjustable='box')
    ax.grid(True, zorder=1)

    # Plot the diagonal line
    ax.plot([y_min, y_max], [y_min, y_max], 'k--', lw=2)

    # Plot target vs. predictions
    ax.plot(targets, predictions, 'o', label='Training Data', color='blue')

    # Compute the RMS error, R2 score, max error
    # Ensure both targets and predictions are NumPy arrays
    targets = targets.numpy() if isinstance(targets, torch.Tensor) else targets
    predictions = predictions.numpy() if isinstance(predictions, torch.Tensor) else predictions
    rms_error = np.sqrt(np.mean((targets - predictions) ** 2))

    # Ensure both targets and predictions are 1D arrays
    targets = targets.flatten() if isinstance(targets, np.ndarray) else targets.numpy().flatten()
    predictions = predictions.flatten() if isinstance(predictions, np.ndarray) else predictions.numpy().flatten()
    r2_score = np.corrcoef(targets, predictions)[0, 1] ** 2
    max_error = np.max(np.abs(targets - predictions))

    # Add text to the plot
    ax.text(
        0.05, 0.95, 
        f'RMS Error: {rms_error:.4f}\nMax Error: {max_error:.4f}\nR2 Score: {r2_score:.4f}', 
        horizontalalignment='left', 
        verticalalignment='top', 
        transform=ax.transAxes, 
        fontsize=10,
        bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=3.0)  # Add background color
    )

    # Save the figure to the model performance snapshots folder
    path = 'model_performance_snapshots/test' if test else 'model_performance_snapshots/train'
    os.makedirs(path, exist_ok=True)
    plt.savefig(f'{path}/model_performance_snapshot_{iteration}.png', dpi=300, bbox_inches='tight')

    plt.close()

def custom_loss(output,target):
    return torch.mean((output-target)**2)


# Evaluate the model performance
def eval_prediction_performance(model, input_tensor, target_tensor):

    model.eval()

    with torch.no_grad():
        val_output = model(input_tensor)
        val_loss = custom_loss(val_output, target_tensor)

    return val_loss

# Define a function to test the network
def evaluate_model(model, dataloader):

    predictions_list = []
    observations_list = []

    # Loop over the dataset
    for inputs, observations in dataloader:

        # Forward pass
        predictions = model(inputs)
        predictions_list.append(predictions)
        observations_list.append(observations)
    
    predictions_tensor = torch.cat(predictions_list, axis=0)
    observations_tensor = torch.cat(observations_list, axis=0)

    return (predictions_tensor, observations_tensor)
def plot_model_performance(model, dataset, data_sampler, denormalize_min, denormalize_max, epoch=0, test=False):

    dataloader=torch.utils.data.DataLoader(dataset, batch_size=1, sampler=data_sampler)

    # Evaluate the model
    (predictions, observations) = evaluate_model(model, dataloader)

    # Denormalize the data
    predictions = ((0.5 * (predictions + 1)) * (denormalize_max - denormalize_min)) + denormalize_min
    observations = ((0.5 * (observations + 1)) * (denormalize_max - denormalize_min)) + denormalize_min
    
    # Convert list of tensors to a simple numpy array
   # predictions = [tensor.numpy() for tensor in predictions]
    predictions = [tensor.detach().numpy() for tensor in predictions]
    #Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.

    predictions_array = np.stack(predictions, axis=0)
    observations = [tensor.numpy() for tensor in observations]
    observations_array = np.stack(observations, axis=0)
    observations_array = observations_array[:,np.newaxis]

    # Plot predictions vs. observations
    fig, axs = plt.subplots(2, 2)
    mgr = plt.get_current_fig_manager()
    mgr.resize(1280, 720)

    if test:
        fig.suptitle('Model Performance on Test Data')
    else:
        fig.suptitle('Model Performance on Training Data')

    voltage_predictions = predictions_array[:, 0]
    voltage_observations = observations_array[:, 0]
    axs[0, 0].grid(True, zorder=1)
    axs[0, 0].set_title('Voltage (V)')
    axs[0, 0].set_xlim([250, 450])
    axs[0, 0].set_ylim([250, 450])
    axs[0, 0].plot(np.linspace(250, 450, 100), np.linspace(250, 450, 100), color='blue', zorder=2)
    axs[0, 0].scatter(voltage_observations, voltage_predictions, color='orange', zorder=2)
    axs[0, 0].xaxis.set_label_text('Observations')
    axs[0, 0].yaxis.set_label_text('Predictions')

    # pressure_drop_anode_predictions = predictions_array[:, 6]
    # pressure_drop_anode_observations = observations_array[:, 6]
    # axs[0, 1].grid(True, zorder=1)
    # axs[0, 1].set_title('Anode Pressure Drop (mbar)')
    # axs[0, 1].set_xlim([0, 500])
    # axs[0, 1].set_ylim([0, 500])
    # axs[0, 1].plot(np.linspace(0, 500, 100), np.linspace(0, 500, 100), color='blue', zorder=2)
    # axs[0, 1].scatter(pressure_drop_anode_observations, pressure_drop_anode_predictions, color='orange', zorder=2)
    # axs[0, 1].xaxis.set_label_text('Observations')
    # axs[0, 1].yaxis.set_label_text('Predictions')

    # pressure_drop_cathode_predictions = predictions_array[:, 7]
    # pressure_drop_cathode_observations = observations_array[:, 7]
    # axs[1, 0].grid(True, zorder=1)
    # axs[1, 0].set_title('Cathode Pressure Drop (mbar)')
    # axs[1, 0].set_xlim([0, 500])
    # axs[1, 0].set_ylim([0, 500])
    # axs[1, 0].plot(np.linspace(0, 500, 100), np.linspace(0, 500, 100), color='blue', zorder=2)
    # axs[1, 0].scatter(pressure_drop_cathode_observations, pressure_drop_cathode_predictions, color='orange', zorder=2)
    # axs[1, 0].xaxis.set_label_text('Observations')
    # axs[1, 0].yaxis.set_label_text('Predictions')

    # pressure_drop_coolant_predictions = predictions_array[:, 8]
    # pressure_drop_coolant_observations = observations_array[:, 8]
    # axs[1, 1].grid(True, zorder=1)
    # axs[1, 1].set_title('Coolant Pressure Drop (mbar)')
    # axs[1, 1].set_xlim([0, 1000])
    # axs[1, 1].set_ylim([0, 1000])
    # axs[1, 1].plot(np.linspace(0, 1000, 100), np.linspace(0, 1000, 100), color='blue', zorder=2)
    # axs[1, 1].scatter(pressure_drop_coolant_observations, pressure_drop_coolant_predictions, color='orange', zorder=2)
    # axs[1, 1].xaxis.set_label_text('Observations')
    # axs[1, 1].yaxis.set_label_text('Predictions')

    plt.tight_layout()

    if test:
        plt.savefig("model_performance_test_{}".format((epoch + 1)) + ".png")
    else:
        plt.savefig("model_performance_train_{}".format((epoch + 1)) + ".png")

    # Close the figure
    plt.close(fig)

    return None
def create_prediction_performance_video(test=True):

    # Change the current working directory
    path = 'model_performance_snapshots/test' if test else 'model_performance_snapshots/train'
    os.chdir(path)

    # Set the path to the folder containing your PNG frames and the output video file name
    frame_folder = os.getcwd()

    output_video = "model_performance_evolution_test.avi" if test else "model_performance_evolution_train.avi"

    # Define the frame rate and frame size
    frame_rate = 5  # Adjust as needed

    # Get a list of the PNG files in the folder
    frame_files = sorted([f for f in os.listdir(frame_folder) if f.startswith("model_performance_snapshot")], key=lambda x: int(''.join(filter(str.isdigit, os.path.splitext(x)[0]))))

    # Extract frame size from first frame
    frame_path = os.path.join(frame_folder, frame_files[0])
    frame = cv2.imread(frame_path)
    height, width, _ = frame.shape

    # Initialize VideoWriter
    fourcc = 0
    out = cv2.VideoWriter(output_video, fourcc, frame_rate, (width, height))

    # Loop through the PNG frames and add them to the video
    for frame_file in frame_files:
        frame_path = os.path.join(frame_folder, frame_file)
        frame = cv2.imread(frame_path)
        out.write(frame)

    # Release the VideoWriter
    out.release()

    print("Video creation for test data complete.") if test else print("Video creation for training data complete.")

    # Change the current working directory back to the experiment folder
    os.chdir("../..")

    return None


# def create_prediction_performance_video_multiple_target(test=True, target=None):
#     """
#     Creates prediction performance videos for the specified targets.
#     Handles folder structure: model_performance_snapshots/test/<target> or
#     model_performance_snapshots/train/<target>.
    
#     Parameters:
#         test (bool): If True, process test data; if False, process train data.
#         target (list): List of targets to process (e.g., ['cell_voltage', 'press_an_out_bara']).
#     """
#     if not target or not isinstance(target, list):
#         raise ValueError("A valid target list must be provided as a list of strings.")

#     # Define the base folder and mode (test/train)
#     # base_path = 'model_performance_snapshots'
#     base_path = 'snapshots'
#     mode_folder = 'test' if test else 'train'

#     # Loop through each target to process
#     for current_target in target:
#         # Construct the path for the current target
#         target_path = os.path.join(base_path, mode_folder, current_target)

#         # Check if the directory exists
#         if not os.path.exists(target_path):
#             raise FileNotFoundError(f"Directory does not exist: {target_path}")

#         # Change to the target directory
#         print(f"Processing target: {current_target}")
#         print(f"Changing directory to: {target_path}")
#         os.chdir(target_path)

#         # Set the output video file name
#         output_video = f"model_performance_evolution_{mode_folder}_{current_target}.avi"

#         # Define the frame rate
#         frame_rate = 5  # Adjust as needed

#         # Get a list of the PNG files in the folder
#         frame_files = sorted(
#             [f for f in os.listdir(target_path) if f.startswith("snapshot")],
#             key=lambda x: int(''.join(filter(str.isdigit, os.path.splitext(x)[0])))
#         )

#         # Ensure there are frames to process
#         if not frame_files:
#             print(f"No frames found for target: {current_target}")
#             os.chdir("../../..")  # Return to the experiment folder
#             continue

#         # Extract frame size from the first frame
#         frame_path = os.path.join(target_path, frame_files[0])
#         frame = cv2.imread(frame_path)
#         height, width, _ = frame.shape

#         # Initialize VideoWriter
#         fourcc = 0  # Choose appropriate codec if needed
#         out = cv2.VideoWriter(output_video, fourcc, frame_rate, (width, height))

#         # Loop through the PNG frames and add them to the video
#         for frame_file in frame_files:
#             frame_path = os.path.join(target_path, frame_file)
#             frame = cv2.imread(frame_path)
#             out.write(frame)

#         # Release the VideoWriter
#         out.release()
#         print(f"Video creation complete for target: {current_target}")

#         # Change back to the base folder
#         os.chdir("../../..")

#     return None



def create_prediction_performance_video_multiple_target(test=True, target=None):
    """
    Creates prediction performance videos for the specified targets.
    Handles folder structure: snapshots/test/<target> or snapshots/train/<target>.
    
    Parameters:
        test (bool): If True, process test data; if False, process train data.
        target (str or list): Single target as a string or list of targets (e.g., ['cell_voltage', 'press_an_out_bara']).
    """
    if not target:
        raise ValueError("A valid target or list of targets must be provided.")
    
    # Ensure target is a list
    if isinstance(target, str):
        target = [target]

    # Define the base folder and mode (test/train)
    base_path = 'model_performance_snapshots'
    mode_folder = 'test' if test else 'train'

    # Define the folder where the videos will be saved
    output_folder = os.path.dirname(base_path)  # Parent directory of 'snapshots'

    for current_target in target:
        # Construct the path for the current target
        target_path = os.path.join(base_path, mode_folder, current_target)

        if not os.path.exists(target_path):
            print(f"Directory does not exist: {target_path}")
            continue

        print(f"Processing target: {current_target}")

        # Set the output video file name in the parent folder
        output_video = os.path.join(
            output_folder, f"model_performance_evolution_{mode_folder}_{current_target}.avi"
        )

        # Frame rate
        frame_rate = 5

        # Get a list of PNG files in the folder
        frame_files = sorted(
            [f for f in os.listdir(target_path) if f.endswith(".png")],
            key=lambda x: int(''.join(filter(str.isdigit, os.path.splitext(x)[0])) or 0)
        )

        if not frame_files:
            print(f"No frames found for target: {current_target}")
            continue

        # Read the first frame to determine frame size
        frame_path = os.path.join(target_path, frame_files[0])
        frame = cv2.imread(frame_path)
        if frame is None:
            print(f"Error reading the first frame: {frame_path}")
            continue
        height, width, _ = frame.shape

        # Initialize VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(output_video, fourcc, frame_rate, (width, height))

        for frame_file in frame_files:
            frame_path = os.path.join(target_path, frame_file)
            frame = cv2.imread(frame_path)
            if frame is not None:
                out.write(frame)
            else:
                print(f"Skipped invalid frame: {frame_path}")

        out.release()
        print(f"Video creation complete: {output_video}")

    return None

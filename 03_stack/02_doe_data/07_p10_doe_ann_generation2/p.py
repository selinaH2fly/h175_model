import numpy as np
import torch

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
import warnings
from gpytorch.utils.warnings import GPInputWarning


#### version from training_ann_model.py (old version)
# def plot_model_performance(model, dataset, data_sampler, denormalize_min, denormalize_max, epoch=0, test=False):

#     dataloader=torch.utils.data.DataLoader(dataset, batch_size=1, sampler=data_sampler)

#     # Evaluate the model
#     (predictions, observations) = evaluate_model(model, dataloader)

#     # Denormalize the data
#     predictions = ((0.5 * (predictions + 1)) * (denormalize_max - denormalize_min)) + denormalize_min
#     observations = ((0.5 * (observations + 1)) * (denormalize_max - denormalize_min)) + denormalize_min
    
#     # Convert list of tensors to a simple numpy array
#     predictions = [tensor.numpy() for tensor in predictions]
#     predictions_array = np.stack(predictions, axis=0)
#     observations = [tensor.numpy() for tensor in observations]
#     observations_array = np.stack(observations, axis=0)

#     # Plot predictions vs. observations
#     fig, axs = plt.subplots(2, 2)
#     mgr = plt.get_current_fig_manager()
#     mgr.resize(1280, 720)

#     if test:
#         fig.suptitle('Model Performance on Test Data')
#     else:
#         fig.suptitle('Model Performance on Training Data')

#     voltage_predictions = predictions_array[:, 0]
#     voltage_observations = observations_array[:, 0]
#     axs[0, 0].grid(True, zorder=1)
#     axs[0, 0].set_title('Voltage (V)')
#     axs[0, 0].set_xlim([250, 450])
#     axs[0, 0].set_ylim([250, 450])
#     axs[0, 0].plot(np.linspace(250, 450, 100), np.linspace(250, 450, 100), color='blue', zorder=2)
#     axs[0, 0].scatter(voltage_observations, voltage_predictions, color='orange', zorder=2)
#     axs[0, 0].xaxis.set_label_text('Observations')
#     axs[0, 0].yaxis.set_label_text('Predictions')

#     pressure_drop_anode_predictions = predictions_array[:, 6]
#     pressure_drop_anode_observations = observations_array[:, 6]
#     axs[0, 1].grid(True, zorder=1)
#     axs[0, 1].set_title('Anode Pressure Drop (mbar)')
#     axs[0, 1].set_xlim([0, 500])
#     axs[0, 1].set_ylim([0, 500])
#     axs[0, 1].plot(np.linspace(0, 500, 100), np.linspace(0, 500, 100), color='blue', zorder=2)
#     axs[0, 1].scatter(pressure_drop_anode_observations, pressure_drop_anode_predictions, color='orange', zorder=2)
#     axs[0, 1].xaxis.set_label_text('Observations')
#     axs[0, 1].yaxis.set_label_text('Predictions')

#     pressure_drop_cathode_predictions = predictions_array[:, 7]
#     pressure_drop_cathode_observations = observations_array[:, 7]
#     axs[1, 0].grid(True, zorder=1)
#     axs[1, 0].set_title('Cathode Pressure Drop (mbar)')
#     axs[1, 0].set_xlim([0, 500])
#     axs[1, 0].set_ylim([0, 500])
#     axs[1, 0].plot(np.linspace(0, 500, 100), np.linspace(0, 500, 100), color='blue', zorder=2)
#     axs[1, 0].scatter(pressure_drop_cathode_observations, pressure_drop_cathode_predictions, color='orange', zorder=2)
#     axs[1, 0].xaxis.set_label_text('Observations')
#     axs[1, 0].yaxis.set_label_text('Predictions')

#     pressure_drop_coolant_predictions = predictions_array[:, 8]
#     pressure_drop_coolant_observations = observations_array[:, 8]
#     axs[1, 1].grid(True, zorder=1)
#     axs[1, 1].set_title('Coolant Pressure Drop (mbar)')
#     axs[1, 1].set_xlim([0, 1000])
#     axs[1, 1].set_ylim([0, 1000])
#     axs[1, 1].plot(np.linspace(0, 1000, 100), np.linspace(0, 1000, 100), color='blue', zorder=2)
#     axs[1, 1].scatter(pressure_drop_coolant_observations, pressure_drop_coolant_predictions, color='orange', zorder=2)
#     axs[1, 1].xaxis.set_label_text('Observations')
#     axs[1, 1].yaxis.set_label_text('Predictions')

#     plt.tight_layout()

#     if test:
#         plt.savefig("model_performance_test_{}".format((epoch + 1)) + ".png")
#     else:
#         plt.savefig("model_performance_train_{}".format((epoch + 1)) + ".png")

#     # Close the figure
#     plt.close(fig)

#     return None


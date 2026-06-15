from pathlib import Path
import os
import sys

from scipy import stats
import nibabel as nib
import torch
from monai.networks.schedulers import DDPMScheduler
from monai.data import DataLoader, Dataset
import utils.simplex_ddpm as simplex_ddpm
import utils.thor_ddpm as thor_ddpm
import utils.dataset_preprocessing as dprepro
import SimpleITK as sitk
import ants
from scipy.ndimage import median_filter, binary_erosion, binary_dilation, binary_fill_holes

from sample import my_sample, sample_thor
from utils.utils import *
import multiprocessing
from tqdm import tqdm

from HD_BET import hd_bet_prediction

def preprocess_image(image_path, template, args, hd_bet_predictor):

    image_data = sitk.ReadImage(image_path)

    out_spacing = (1.0, 1.0, 1.0)
    original_spacing = image_data.GetSpacing()
    original_size = image_data.GetSize()
    
    out_size = [
        int(np.round(original_size[0] * (original_spacing[0] / out_spacing[0]))),
        int(np.round(original_size[1] * (original_spacing[1] / out_spacing[1]))),
        int(np.round(original_size[2] * (original_spacing[2] / out_spacing[2])))]

    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing(out_spacing)
    resample.SetSize(out_size)
    resample.SetOutputDirection(image_data.GetDirection())
    resample.SetOutputOrigin(image_data.GetOrigin())
    resample.SetTransform(sitk.Transform())
    resample.SetDefaultPixelValue(image_data.GetPixelIDValue())
    resample.SetInterpolator(sitk.sitkBSpline)


    # Resampling to 1mm isotropic spacing
    resampled_image = resample.Execute(image_data)
    # Orientation to RAS
    resampled_image = sitk.DICOMOrient(resampled_image, 'RAS')
    patient_folder = os.path.basename(image_path).replace('.nii.gz', '')
    resampled_temp_path = os.path.join(args.output_folder,patient_folder,f"{os.path.basename(image_path)}_resampled.nii.gz")
    sitk.WriteImage(resampled_image, resampled_temp_path)

    # Skull stripping using HD-BET
    
    try:
        image_to_register = resampled_temp_path.replace('.nii.gz', '_skullstripped.nii.gz')
        hd_bet_predictor.predict(input_file_or_folder=resampled_temp_path, output_file_or_folder=image_to_register)
    except Exception as e:
        dtprint(f"Error during HD-BET skullstrip for image {image_path}: {e}")
        image_to_register = resampled_temp_path

    image_array = ants.image_read(image_to_register).numpy()

    ants_image = ants.from_numpy(
        data=image_array,
        origin=resampled_image.GetOrigin(),
        spacing=resampled_image.GetSpacing(),
        direction=np.array(resampled_image.GetDirection()).reshape(3, 3)
    )

    registration = ants.registration(fixed=template, moving=ants_image, type_of_transform='Similarity') # https://antspy.readthedocs.io/en/latest/registration.html types of transforms
    registered_image = registration['warpedmovout']

    # delete the temporary resampled image
    os.remove(resampled_temp_path)

    return registered_image


def preprocessing(args, image_path_list, device):
    
    # misc setup
    if args.sequence == "ADC":
        template = ants.image_read("templates/template_adc_128.nii.gz")
    elif args.sequence == "FLAIR":
        template = ants.image_read("templates/template_flair_128.nii.gz")
    

    hd_bet_predictor = hd_bet_prediction.get_hdbet_predictor(use_tta=False, device=device, verbose=False)

    with multiprocessing.Pool() as pool:
        registered_images = pool.starmap(preprocess_image, [(img_path, template, args, hd_bet_predictor) for img_path in image_path_list])

    if args.save_preprocessed_images:
        for idx, registered_image in enumerate(registered_images):
            image_name = os.path.basename(image_path_list[idx])
            patient_folder = image_name.split('.')[0]
            output_path = os.path.join(args.output_folder,patient_folder,f"{image_name.split('.')[0]}_preprocessed.nii.gz")
            ants.image_write(registered_image, output_path)
            dtprint(f"Saved preprocessed image to {output_path}")


def inference(args, device, model, infer_scheduler, batch_paths):

    basic_affine = nib.load(batch_paths[0]).affine
    val_transforms = define_instance(args, "val_transforms")
    image_dataset = Dataset(data=batch_paths, transform=val_transforms)

    image_loader = DataLoader(
        image_dataset,
        batch_size=len(batch_paths),
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )
    
    batch = next(iter(image_loader)).to(device)

    infered_images = []

    for inference_idx in range(args.nb_inferences):
        dtprint(f"inference {inference_idx+1}/{args.nb_inferences}")
        infered_slices = []

        # infer slice by slice
        for slice_idx in tqdm(range(args.slice_indexes_start, args.slice_indexes_end)):
            if args.thor["enable"]:
                _, pseudo_anomaly_masks_processed = sample_thor(args, model, device, batch[...,slice_idx], infer_scheduler, timesteps=args.noise["num_timesteps_inference"], return_intermediates=False)
                infered_slice = torch.Tensor(stats.hmean(np.stack([p.cpu() for p in pseudo_anomaly_masks_processed]), axis=0)).to(device)
            else:
                infered_slice = my_sample(args, model, device, batch[...,slice_idx], infer_scheduler, timesteps=args.noise["num_timesteps_inference"], return_intermediates=False)
            
            infered_slices.append(infered_slice.unsqueeze(-1))

        # stack the slices back to a 3D volume
        infered_images.append(torch.cat(infered_slices, dim=-1))
    
    average_infered_image = torch.mean(torch.stack(infered_images, dim=0), dim=0)
    

    # go through infered images in the batch
    for b in range(average_infered_image.shape[0]):
        average_infered_image[b] = torch.clamp(scale_intensity_from_histogram_peak(average_infered_image[b], 2.0/7.0), 0.0, 1.0)

    # make the anomaly map (difference between infered and original)
    final_anomaly_map = torch.zeros_like(batch)
    final_anomaly_map[...,args.slice_indexes_start:args.slice_indexes_end] = torch.abs(average_infered_image - batch[...,args.slice_indexes_start:args.slice_indexes_end])


    # save the images
    for idx_in_batch in range(final_anomaly_map.shape[0]):

        image_name = os.path.basename(batch_paths[idx_in_batch])
        patient_folder = image_name.split('.')[0].replace('_preprocessed','')
        output_path = os.path.join(args.output_folder,patient_folder,f"{image_name.split('.')[0].replace('_preprocessed', '')}_ano_map.nii.gz")

        dtprint(f"Saving anomaly map for image {image_name} at {output_path}")

        nib.save(nib.Nifti1Image(final_anomaly_map[idx_in_batch].squeeze().cpu().numpy(), basic_affine), output_path)

        # median filter anomaly map post processing
        if args.use_post_processing:
            final_anomaly_map_to_filter = final_anomaly_map[idx_in_batch]
            dtprint(f"final_anomaly_map_to_filter shape before median filter: {final_anomaly_map_to_filter.shape}")
            if len(final_anomaly_map_to_filter.shape) == 5:
                final_anomaly_map_to_filter = final_anomaly_map_to_filter.squeeze(0).squeeze(0)
            if len(final_anomaly_map_to_filter.shape) == 4:
                final_anomaly_map_to_filter = final_anomaly_map_to_filter.squeeze(0)

            filtered_ano_map = median_filter(final_anomaly_map_to_filter.cpu().numpy(), size=args.post_processing["median_filter_size"])
            output_path = os.path.join(args.output_folder,patient_folder,f"{image_name.split('.')[0].replace('_preprocessed', '')}_ano_map_post_proc.nii.gz")
            nib.save(nib.Nifti1Image(filtered_ano_map, basic_affine), output_path)


def segmentations(args, batch_paths):

    for path in batch_paths:
        image_name = os.path.basename(path)
        patient_folder = image_name.split('.')[0].replace('_preprocessed','')
        if args.use_post_processing:
            ano_map_path = os.path.join(args.output_folder,patient_folder,f"{image_name.split('.')[0].replace('_preprocessed', '')}_ano_map_post_proc.nii.gz")
        else:
            ano_map_path = os.path.join(args.output_folder,patient_folder,f"{image_name.split('.')[0].replace('_preprocessed', '')}_ano_map.nii.gz")
        

        # load the anomaly map
        ano_map = nib.load(ano_map_path).get_fdata()

        # threshold the anomaly map to create a binary segmentation map
        
        segmentation_map = (ano_map > args.segmentation_threshold).astype(np.uint8)

        # save the segmentation map
        seg_output_path = os.path.join(args.output_folder,patient_folder,f"{image_name.split('.')[0]}_segmentation.nii.gz")
        nib.save(nib.Nifti1Image(segmentation_map, nib.load(path).affine), seg_output_path)

        # if post processing is enabled, apply erosion followed by dilation and binary fill holes
        if args.use_post_processing:

            if args.post_processing["erosion_dilation_steps"] > 0:
                # apply binary erosion
                segmentation_map = binary_erosion(segmentation_map, iterations=args.post_processing["erosion_dilation_steps"])

                # apply binary dilation
                segmentation_map = binary_dilation(segmentation_map, iterations=args.post_processing["erosion_dilation_steps"])

            # apply binary fill holes
            if args.post_processing["fill_holes"]:
                segmentation_map = binary_fill_holes(segmentation_map)

            # save the post processed segmentation map
            post_proc_output_path = os.path.join(args.output_folder,patient_folder,f"{image_name.split('.')[0]}_segmentation_post_proc.nii.gz")
            nib.save(nib.Nifti1Image(segmentation_map.astype(np.uint8), nib.load(path).affine), post_proc_output_path)

def process_files(args) -> None:

    # Image paths
    image_paths = sorted([str(path) for path in Path(args.input_folder).glob("*.nii*")])
    if not image_paths:
        raise FileNotFoundError(f"No NIfTI files found in input folder: {args.input_folder}")
    
    # Remove already processed files if replace_files is False
    already_processed_files = []
    if not args.replace_files:
        for image_path in image_paths:
            if os.path.exists(args.output_folder+os.path.basename(image_path).replace('.nii.gz', '')+f"/{os.path.basename(image_path).split('.')[0]}_ano_map.nii.gz"):
                dtprint(f"Skipping already processed file: {image_path}")
                already_processed_files.append(image_path)
                
        image_paths = [path for path in image_paths if path not in already_processed_files]
    
    os.makedirs(args.output_folder, exist_ok=True)
    
    # cuda setup
    device = torch.device(f"cuda:{args.gpu_device}" if torch.cuda.is_available() else "cpu")
    DEVICE_TYPE = f"cuda:{args.gpu_device}" if torch.cuda.is_available() else "cpu"
    if device.type == "cpu":
        print("Warning: No GPU found, using CPU. Inference may be slow.")

    # Choose a batch size depending on the number of images and available GPU memory
    batch_size = 1

    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory
        gpu_memory_gb = gpu_memory / (1024**3)

        if gpu_memory_gb >= 16: # GB
            batch_size = 8
        if gpu_memory_gb >= 32:
            batch_size = 16
        if gpu_memory_gb >= 64:
            batch_size = 32
        if gpu_memory_gb >= 128:
            batch_size = 64
    
        dtprint(f"GPU memory: {gpu_memory_gb:.2f} GB, setting batch size to {batch_size}")

    batch_size = min(batch_size, len(image_paths))


    # model
    model = define_instance(args, "network_def").to(device)

    if args.sequence == "ADC":
        model_path = args.models_folder+"adc_2d_ddpm_model.pth"
    elif args.sequence == "FLAIR":
        model_path = args.models_folder+"flair_2d_ddpm_model.pth"

    model.load_state_dict(torch.load(model_path, map_location=DEVICE_TYPE))
    model.eval()

    # diffusion scheduler
    if args.noise["type"] == "simplex":
        infer_scheduler = simplex_ddpm.SimplexDDPMScheduler(num_train_timesteps=args.noise["num_timesteps_full_noise"], schedule=args.noise["schedule"], octaves=args.noise["simplex_octaves"], persistence=args.noise["simplex_persistence"], frequency=args.noise["simplex_frequency"], normalize=args.noise["normalize"])

    elif args.noise["type"] == "gaussian":
        infer_scheduler = DDPMScheduler(num_train_timesteps=args.noise["num_timesteps_full_noise"], schedule=args.noise["schedule"])


    # image paths
    batch_image_paths = [image_paths[i:i + batch_size] for i in range(0, len(image_paths), batch_size)]
    

    for batch_idx, batch_paths in enumerate(batch_image_paths):
        dtprint(f"Processing batch {batch_idx+1}/{len(batch_image_paths)} with {len(batch_paths)} images...")

        # one folder per patient
        for path in batch_paths:
            image_name = os.path.basename(path)
            patient_folder = image_name.split('.')[0]
            os.makedirs(os.path.join(args.output_folder,patient_folder), exist_ok=True)

        # Preprocessing
        if args.already_preprocessed == False:
            
            dtprint(f"Preprocessing enabled")
            if args.save_preprocessed_images:
                dtprint(f"Preprocessed images will be saved")
            

            preprocessing(args, batch_paths, device)

            dtprint("Preprocessing completed.")

            batch_paths = [os.path.join(args.output_folder,os.path.basename(path).replace('.nii.gz',''),os.path.basename(path).replace('.nii.gz', '_preprocessed.nii.gz')) for path in batch_paths]

        # Inference
        dtprint("Starting inference...")
        inference(args, device, model, infer_scheduler, batch_paths)

        # Segmentation maps
        if args.save_segmentations:
            dtprint("Starting segmentation map generation...")
            segmentations(args, batch_paths)







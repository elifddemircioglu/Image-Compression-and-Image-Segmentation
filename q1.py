#Çağdaş Öztürk 2580884
#Elif Duygu Demircioğlu 2580488


import glob
import numpy as np
import cv2
import os
import pickle
from scipy.fftpack import dct, idct
import heapq
from collections import Counter
import struct
from metric import calculate_mse


def convert_dct(block):
    
    block_shifted = block.astype(float) - 128

    coeffs = dct(dct(block_shifted.T, norm='ortho').T, norm='ortho')
    
    return coeffs

def inverse_dct(coeffs):

    # Convert to float for idct (scipy expects float arrays)
    # This handles the case where coeffs are int (from quantized coefficients)
    coeffs = coeffs.copy().astype(float)
    
    # Reverse the DC coefficient division (multiply by 10) and ac's by 8
    coeffs[0, 0] = coeffs[0, 0] * 10

    for row in range(8):
        for col in range(8):
            if(row == 0 and col == 0):
                continue
            coeffs[row, col] = coeffs[row, col] * 8

    inv_block = idct(idct(coeffs.T, norm='ortho').T, norm='ortho')
    
    block = inv_block + 128
    block = np.clip(block, 0, 255)
    
    return block

def coeff_zeroing(coeffs, debug=False, threshold=8):

    modified_coeffs = coeffs.copy()
    
    for row in range(8):
        for col in range(8):

            if row == 0 and col == 0:
                modified_coeffs[row, col] =  modified_coeffs[row, col] / 10
                continue
            # Zero out bottom-right triangle: positions where row + col >= threshold
            if row + col >= threshold:
                modified_coeffs[row, col] = 0
            else:
                modified_coeffs[row, col] =  modified_coeffs[row, col] / 8

    modified_coeffs = np.round(modified_coeffs).astype(int)

    return modified_coeffs

def build_huffman_tree(stream):

    if len(stream) == 0:
        return {}
    
    frequencies = Counter(stream)
    
    # Create heap: [frequency, [symbol, code]]
    heap = [[freq, [sym, ""]] for sym, freq in frequencies.items()]
    heapq.heapify(heap)
    
    # Build tree
    while len(heap) > 1:
        lo = heapq.heappop(heap)
        hi = heapq.heappop(heap)
        
        # Assign 0 to left branch, 1 to right branch
        for pair in lo[1:]:
            pair[1] = '0' + pair[1]
        for pair in hi[1:]:
            pair[1] = '1' + pair[1]
        
        heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])
    
    # Extract dictionary
    huffman_map = {pair[0]: pair[1] for pair in heapq.heappop(heap)[1:]}
    return huffman_map

def huffman_encode_stream(stream, name="Stream"):

    if len(stream) == 0:
        return {}, "", 0
    
    # Build Huffman tree
    huff_dict = build_huffman_tree(stream)
    
    # Encode stream
    encoded_bitstream = "".join(huff_dict[symbol] for symbol in stream)
    compressed_bits = len(encoded_bitstream)
    
    return huff_dict, encoded_bitstream, compressed_bits

def huffman_decode_stream(encoded_bitstream, huff_dict, stream_length):

    if len(encoded_bitstream) == 0:
        return []
    
    reverse_dict = {code: symbol for symbol, code in huff_dict.items()}
    
    decoded_stream = []
    current_code = ""
    
    for bit in encoded_bitstream:
        current_code += bit
        if current_code in reverse_dict:
            decoded_stream.append(reverse_dict[current_code])
            current_code = ""
    
    if len(decoded_stream) != stream_length:
        print(f"Warning: Decoded stream length ({len(decoded_stream)}) doesn't match expected length ({stream_length})")
    
    return decoded_stream

def reconstruct_dc_from_residuals(dc_residuals):

    if len(dc_residuals) == 0:
        return []
    
    dc_values = []
    last_dc = 0  # Starting pivot (same as in extract_dc_residuals)
    
    for residual in dc_residuals:
        current_dc = last_dc + residual
        dc_values.append(current_dc)
        last_dc = current_dc
    
    return dc_values

def extract_dc_residuals(all_blocks_coeffs):

    num_rows = len(all_blocks_coeffs)
    num_cols = len(all_blocks_coeffs[0])
    
    dc_residuals = []
    last_dc = 0  # Starting pivot
    
    # Process blocks in snake pattern (left-to-right, then right-to-left)
    for row in range(num_rows):
        if row % 2 == 0:
            # Even rows: left to right
            for col in range(num_cols):
                block = all_blocks_coeffs[row][col]
                current_dc = block[0, 0]  # DC coefficient is at position [0,0]
                residual = current_dc - last_dc
                dc_residuals.append(residual)

                last_dc = current_dc
        else:
            # Odd rows: right to left
            for col in range(num_cols - 1, -1, -1):
                block = all_blocks_coeffs[row][col]
                current_dc = block[0, 0]  # DC coefficient is at position [0,0]
                residual = current_dc - last_dc
                dc_residuals.append(residual)
                
                last_dc = current_dc
    
    return dc_residuals

def extract_ac_coefficients(all_blocks_coeffs, threshold=8):

    num_rows = len(all_blocks_coeffs)
    num_cols = len(all_blocks_coeffs[0])
    ac_coefficients = []
    
    for row in range(num_rows):
        for col in range(num_cols):
            block = all_blocks_coeffs[row][col]
            # Extract only non-zero AC coefficients (top-left triangle)
            for i in range(8):
                for j in range(8):
                    if (i == 0 and j == 0):
                        continue  # Skip DC
                    if i + j < threshold:
                        ac_coefficients.append(block[i, j])
    
    return ac_coefficients

def map_ac_coefficients(ac_coefficients, num_codes=32):
    # Find the range of AC coefficients
    ac_array = np.array(ac_coefficients)
    min_val = int(np.min(ac_array))
    max_val = int(np.max(ac_array))
    
    # Create symmetric bins with higher precision near zero
    mapped_codes = []
    inverse_map = {}
    
    # Calculate bin boundaries
    abs_max = max(abs(min_val), abs(max_val))
    
    if abs_max == 0:
        # All zeros
        mapped_codes = [0] * len(ac_coefficients)
        inverse_map[0] = 0.0
        return mapped_codes, inverse_map
    
    # Create bins: finer bins near zero, coarser bins away from zero
    codes = []
    reconstructed_values = []
    
    # Map 0 to code 0
    codes.append(0)
    reconstructed_values.append(0.0)
    
    # For positive values: create bins
    num_positive_bins = (num_codes - 1) // 2
    num_negative_bins = num_codes - 1 - num_positive_bins
    
    # Positive bins: use exponential-like spacing for finer quantization near zero
    positive_bins = []
    for i in range(1, num_positive_bins + 1):
        ratio = i / num_positive_bins
        value = abs_max * (ratio ** 1.5)
        positive_bins.append(value)
    
    # Negative bins: symmetric
    negative_bins = [-b for b in reversed(positive_bins)]
    
    # Create all bins
    all_bins = negative_bins + [0.0] + positive_bins
    
    # Create mapping and inverse mapping
    for code, bin_val in enumerate(all_bins):
        reconstructed_values.append(bin_val)
    
    # Map each AC coefficient to nearest bin
    for ac_val in ac_coefficients:
        ac_float = float(ac_val)
        # Find nearest bin
        distances = [abs(ac_float - bin_val) for bin_val in all_bins]
        nearest_idx = np.argmin(distances)
        mapped_codes.append(nearest_idx)
    
    # Create inverse map
    for code in range(len(all_bins)):
        inverse_map[code] = all_bins[code]
    
    return mapped_codes, inverse_map

def unmap_ac_coefficients(mapped_codes, inverse_map):

    reconstructed_ac_coefficients = [inverse_map[code] for code in mapped_codes]
    return reconstructed_ac_coefficients

def process_channel_to_blocks(channel_img, quantize=False, threshold=8):
    """
    Processes a single channel image: padding and DCT.
    If quantize=True, also applies quantization.
    """
    orig_h, orig_w = channel_img.shape[:2]
    
    # Calculate padding to make dimensions multiples of 8
    pad_h = (8 - (orig_h % 8)) % 8
    pad_w = (8 - (orig_w % 8)) % 8
    
    # Pad the image
    padded_img = cv2.copyMakeBorder(channel_img, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
    h, w = padded_img.shape
    
    # Process blocks
    blocks_h = h // 8
    blocks_w = w // 8
    
    # Store processed blocks
    all_blocks = [[None for _ in range(blocks_w)] for _ in range(blocks_h)]
    
    for i in range(blocks_h):
        for j in range(blocks_w):
            # Extract 8x8 block
            block = padded_img[i*8:(i+1)*8, j*8:(j+1)*8]
            
            # Convert to DCT
            coeffs = convert_dct(block)
            
            # Apply quantization only if requested
            if quantize:
                modified_coeffs = coeff_zeroing(coeffs, threshold=threshold)
            else:
                modified_coeffs = coeffs
            
            # Store processed block
            all_blocks[i][j] = modified_coeffs
    
    return all_blocks, orig_h, orig_w, blocks_h, blocks_w

# ========== Main Algorithm Functions ==========

def mapper_algorithm(img, **kwargs):

    print("  [Mapper] Transform applied (DCT).")
    
    if len(img.shape) == 3:
        # RGB image - process each channel
        channels = 3
        all_channel_blocks = []
        metadata = {}
        
        for channel in range(3):
            channel_img = img[:, :, channel]
            # Only do padding and DCT, no quantization
            blocks, orig_h, orig_w, blocks_h, blocks_w = process_channel_to_blocks(
                channel_img, quantize=False, threshold=kwargs.get('threshold', 8))
            all_channel_blocks.append(blocks)
            
            # Store metadata (same for all channels)
            if channel == 0:
                metadata = {
                    'orig_h': orig_h,
                    'orig_w': orig_w,
                    'blocks_h': blocks_h,
                    'blocks_w': blocks_w,
                    'channels': channels,
                    'threshold': kwargs.get('threshold', 8)
                }
        
        mapper_output = {
            'blocks': all_channel_blocks,
            'metadata': metadata
        }
    else:
        # Grayscale image
        blocks, orig_h, orig_w, blocks_h, blocks_w = process_channel_to_blocks(
            img, quantize=False, threshold=kwargs.get('threshold', 8))
        mapper_output = {
            'blocks': [blocks],  # Single channel in list
            'metadata': {
                'orig_h': orig_h,
                'orig_w': orig_w,
                'blocks_h': blocks_h,
                'blocks_w': blocks_w,
                'channels': 1,
                'threshold': kwargs.get('threshold', 8)
            }
        }
    
    return mapper_output


def quantizer_algorithm(mapper_output, **kwargs):

    threshold = mapper_output['metadata']['threshold']
    q_step = kwargs.get('q_step', threshold)  # Use threshold as quantization step
    num_ac_codes = kwargs.get('num_ac_codes', 32)
    
    print(f"  [Quantizer] Quantizing with threshold={threshold}...")
    
    # Apply quantization to all blocks
    quantized_blocks = []
    dc_residuals_list = []
    mapped_ac_codes_list = []
    ac_inverse_maps_list = []
    
    for channel_blocks in mapper_output['blocks']:
        quantized_channel_blocks = []
        for row in channel_blocks:
            quantized_row = []
            for block in row:
                # Apply quantization to each block
                quantized_block = coeff_zeroing(block, threshold=threshold)
                quantized_row.append(quantized_block)
            quantized_channel_blocks.append(quantized_row)
        quantized_blocks.append(quantized_channel_blocks)
        
        # Extract DC residuals from quantized blocks
        dc_residuals = extract_dc_residuals(quantized_channel_blocks)
        dc_residuals_list.append(dc_residuals)
        
        # Extract AC coefficients from quantized blocks
        ac_coefficients = extract_ac_coefficients(quantized_channel_blocks, threshold=threshold)
        
        # Map AC coefficients to codes
        mapped_ac_codes, ac_inverse_map = map_ac_coefficients(ac_coefficients, num_codes=num_ac_codes)
        mapped_ac_codes_list.append(mapped_ac_codes)
        ac_inverse_maps_list.append(ac_inverse_map)
    
    quantized_indices = {
        'blocks': quantized_blocks,
        'dc_residuals': dc_residuals_list,
        'mapped_ac_codes': mapped_ac_codes_list,
        'ac_inverse_maps': ac_inverse_maps_list,
        'metadata': mapper_output['metadata']
    }
    
    return quantized_indices


def encoder_algorithm(quantized_indices, **kwargs):
    """
    Encodes integers to a compact bitstream/bytestream using Huffman encoding.
    Output: Bytes (YOFF format).
    """
    print("  [Encoder] Compressing stream...")
    
    metadata = quantized_indices['metadata']
    dc_residuals_list = quantized_indices['dc_residuals']
    mapped_ac_codes_list = quantized_indices['mapped_ac_codes']
    ac_inverse_maps_list = quantized_indices['ac_inverse_maps']
    
    threshold = metadata['threshold']
    num_ac_codes = kwargs.get('num_ac_codes', 32)
    
    # Apply Huffman encoding to each channel
    huff_data_residuals = []
    huff_data_ac_list = []
    
    for channel_idx in range(len(dc_residuals_list)):
        # Apply Huffman encoding to DC residuals
        huff_dict_res, encoded_bitstream_res, compressed_bits_res = huffman_encode_stream(
            dc_residuals_list[channel_idx], f"DC Residuals - Channel {channel_idx}")
        huff_data_residuals.append((huff_dict_res, encoded_bitstream_res, compressed_bits_res))
        
        # Apply Huffman encoding to mapped AC codes
        huff_dict_ac, encoded_bitstream_ac, compressed_bits_ac = huffman_encode_stream(
            mapped_ac_codes_list[channel_idx], f"AC Coefficients - Channel {channel_idx}")
        huff_data_ac_list.append((huff_dict_ac, encoded_bitstream_ac, compressed_bits_ac))
    
    # Save to YOFF format
    encoded_stream = save_to_yoff_bytes(
        huff_data_residuals=huff_data_residuals,
        huff_data_ac=huff_data_ac_list,
        ac_inverse_maps=ac_inverse_maps_list,
        image_height=metadata['orig_h'],
        image_width=metadata['orig_w'],
        blocks_h=metadata['blocks_h'],
        blocks_w=metadata['blocks_w'],
        threshold=threshold,
        num_ac_codes=num_ac_codes
    )
    
    return encoded_stream


def load_from_yoff(yoff_path):
    """
    Loads compressed image data from a .yoff file.
    
    Args:
        yoff_path: Path to .yoff file
    
    Returns:
        Dictionary containing:
            - image_height, image_width, channels
            - blocks_h, blocks_w
            - threshold, num_ac_codes
            - channel_data: List of dictionaries, one per channel, containing:
                - dc_count, dc_huff_dict, dc_bitstream, dc_bits
                - ac_count, ac_huff_dict, ac_bitstream, ac_bits
                - ac_inverse_map
    """
    with open(yoff_path, 'rb') as f:
        # Read magic number
        magic = f.read(4)
        if magic != b'YOFF':
            raise ValueError(f"Invalid file format. Expected 'YOFF' magic number, got {magic}")
        
        # Read version
        version = struct.unpack('H', f.read(2))[0]
        if version != 1:
            raise ValueError(f"Unsupported version: {version}")
        
        # Read image dimensions
        image_height, image_width, channels = struct.unpack('III', f.read(12))
        
        # Read block dimensions
        blocks_h, blocks_w = struct.unpack('HH', f.read(4))
        
        # Read threshold and num_ac_codes
        threshold, num_ac_codes = struct.unpack('BB', f.read(2))
        
        channel_data = []
        
        # Read data for each channel
        for channel_idx in range(channels):
            # Read DC data
            dc_count = struct.unpack('I', f.read(4))[0]
            dc_dict_size = struct.unpack('I', f.read(4))[0]
            dc_dict_bytes = f.read(dc_dict_size)
            dc_huff_dict = pickle.loads(dc_dict_bytes)
            
            dc_bitstream_bytes_size = struct.unpack('I', f.read(4))[0]
            dc_bits = struct.unpack('I', f.read(4))[0]
            dc_bitstream_bytes = f.read(dc_bitstream_bytes_size)
            
            # Convert bytes back to bitstring
            dc_bitstream = ''.join(format(byte, '08b') for byte in dc_bitstream_bytes)
            dc_bitstream = dc_bitstream[:dc_bits]  # Trim to actual bit length
            
            # Read AC data
            ac_count = struct.unpack('I', f.read(4))[0]
            ac_dict_size = struct.unpack('I', f.read(4))[0]
            ac_dict_bytes = f.read(ac_dict_size)
            ac_huff_dict = pickle.loads(ac_dict_bytes)
            
            ac_bitstream_bytes_size = struct.unpack('I', f.read(4))[0]
            ac_bits = struct.unpack('I', f.read(4))[0]
            ac_bitstream_bytes = f.read(ac_bitstream_bytes_size)
            
            # Convert bytes back to bitstring
            ac_bitstream = ''.join(format(byte, '08b') for byte in ac_bitstream_bytes)
            ac_bitstream = ac_bitstream[:ac_bits]  # Trim to actual bit length
            
            # Read AC inverse map
            ac_inverse_map_size = struct.unpack('I', f.read(4))[0]
            ac_inverse_map_bytes = f.read(ac_inverse_map_size)
            ac_inverse_map = pickle.loads(ac_inverse_map_bytes)
            
            channel_data.append({
                'dc_count': dc_count,
                'dc_huff_dict': dc_huff_dict,
                'dc_bitstream': dc_bitstream,
                'dc_bits': dc_bits,
                'ac_count': ac_count,
                'ac_huff_dict': ac_huff_dict,
                'ac_bitstream': ac_bitstream,
                'ac_bits': ac_bits,
                'ac_inverse_map': ac_inverse_map
            })
    
    return {
        'image_height': image_height,
        'image_width': image_width,
        'channels': channels,
        'blocks_h': blocks_h,
        'blocks_w': blocks_w,
        'threshold': threshold,
        'num_ac_codes': num_ac_codes,
        'channel_data': channel_data
    }


def reconstruction_algorithm(compressed_data, **kwargs):
    """
    Reconstructs the image from compressed YOFF data or quantized indices.
    
    Args:
        compressed_data: Either:
            - Path to .yoff file (string), OR
            - Dictionary with quantized_indices (for backward compatibility)
    
    Output: RGB Image (uint8).
    """
    print("  [Reconstruction] Rebuilding image...")
    
    # Check if input is a file path (string) or data dictionary
    if isinstance(compressed_data, str):
        # Load from YOFF file
        data = load_from_yoff(compressed_data)
        
        image_height = data['image_height']
        image_width = data['image_width']
        channels = data['channels']
        blocks_h = data['blocks_h']
        blocks_w = data['blocks_w']
        threshold = data['threshold']
        
        reconstructed_channels = []
        
        for channel_idx in range(channels):
            channel_info = data['channel_data'][channel_idx]
            
            # Decode DC residuals
            dc_residuals = huffman_decode_stream(
                channel_info['dc_bitstream'],
                channel_info['dc_huff_dict'],
                channel_info['dc_count']
            )
            
            # Reconstruct DC values from residuals
            dc_values = reconstruct_dc_from_residuals(dc_residuals)
            
            # Decode AC codes
            ac_codes = huffman_decode_stream(
                channel_info['ac_bitstream'],
                channel_info['ac_huff_dict'],
                channel_info['ac_count']
            )
            
            # Unmap AC codes to coefficients
            ac_coefficients = unmap_ac_coefficients(ac_codes, channel_info['ac_inverse_map'])
            
            # Reconstruct blocks
            # Create empty blocks
            reconstructed_blocks = [[np.zeros((8, 8), dtype=float) for _ in range(blocks_w)] for _ in range(blocks_h)]
            
            # Fill DC coefficients (snake pattern)
            dc_idx = 0
            for i in range(blocks_h):
                if i % 2 == 0:
                    for j in range(blocks_w):
                        reconstructed_blocks[i][j][0, 0] = dc_values[dc_idx]
                        dc_idx += 1
                else:
                    for j in range(blocks_w - 1, -1, -1):
                        reconstructed_blocks[i][j][0, 0] = dc_values[dc_idx]
                        dc_idx += 1
            
            # Fill AC coefficients
            ac_idx = 0
            for i in range(blocks_h):
                for j in range(blocks_w):
                    for row in range(8):
                        for col in range(8):
                            if (row == 0 and col == 0):
                                continue
                            if row + col < threshold:
                                reconstructed_blocks[i][j][row, col] = ac_coefficients[ac_idx]
                                ac_idx += 1
            
            # Reconstruct image from blocks
            padded_h = blocks_h * 8
            padded_w = blocks_w * 8
            reconstructed_channel = np.zeros((padded_h, padded_w), dtype=float)
            
            for i in range(blocks_h):
                for j in range(blocks_w):
                    reconstructed_block = inverse_dct(reconstructed_blocks[i][j])
                    reconstructed_channel[i*8:(i+1)*8, j*8:(j+1)*8] = reconstructed_block
            
            # Crop to original size
            reconstructed_channel = reconstructed_channel[:image_height, :image_width]
            reconstructed_channels.append(reconstructed_channel)
        
        # Stack channels
        if channels == 3:
            reconstructed_image = np.stack(reconstructed_channels, axis=2)
        else:
            reconstructed_image = reconstructed_channels[0]
        
        # Clip and convert to uint8
        reconstructed_image = np.clip(reconstructed_image, 0, 255).astype(np.uint8)
        
        return reconstructed_image
    
    else:
        # Backward compatibility: reconstruct from quantized_indices
        quantized_indices = compressed_data
        blocks = quantized_indices['blocks']
        metadata = quantized_indices['metadata']
        
        threshold = metadata['threshold']
        orig_h = metadata['orig_h']
        orig_w = metadata['orig_w']
        blocks_h = metadata['blocks_h']
        blocks_w = metadata['blocks_w']
        
        reconstructed_channels = []
        
        for channel_blocks in blocks:
            # Reconstruct blocks from quantized coefficients
            padded_h = blocks_h * 8
            padded_w = blocks_w * 8
            reconstructed_channel = np.zeros((padded_h, padded_w), dtype=float)
            
            for i in range(blocks_h):
                for j in range(blocks_w):
                    # Inverse DCT to get image block
                    reconstructed_block = inverse_dct(channel_blocks[i][j])
                    reconstructed_channel[i*8:(i+1)*8, j*8:(j+1)*8] = reconstructed_block
            
            # Crop to original size
            reconstructed_channel = reconstructed_channel[:orig_h, :orig_w]
            reconstructed_channels.append(reconstructed_channel)
        
        # Stack channels
        if len(reconstructed_channels) == 3:
            reconstructed_image = np.stack(reconstructed_channels, axis=2)
        else:
            reconstructed_image = reconstructed_channels[0]
        
        # Clip and convert to uint8
        reconstructed_image = np.clip(reconstructed_image, 0, 255).astype(np.uint8)
        
        return reconstructed_image


def save_to_yoff_bytes(huff_data_residuals, huff_data_ac, ac_inverse_maps, 
                       image_height, image_width, blocks_h, blocks_w, threshold=8, num_ac_codes=32):
    """
    Saves compressed image data to YOFF format and returns as bytes.
    """
    import io
    
    f = io.BytesIO()
    
    # Write magic number
    f.write(b'YOFF')
    
    # Write version (1)
    f.write(struct.pack('H', 1))
    
    # Write image dimensions
    channels = len(huff_data_residuals)
    f.write(struct.pack('III', image_height, image_width, channels))
    
    # Write block dimensions
    f.write(struct.pack('HH', blocks_h, blocks_w))
    
    # Write threshold and num_ac_codes
    f.write(struct.pack('BB', threshold, num_ac_codes))
    
    # Write data for each channel
    for channel_idx in range(channels):
        huff_dict_dc, bitstream_dc, _ = huff_data_residuals[channel_idx]
        huff_dict_ac, bitstream_ac, _ = huff_data_ac[channel_idx]
        ac_inverse_map = ac_inverse_maps[channel_idx]
        
        # Calculate counts
        dc_count = blocks_h * blocks_w
        
        num_ac_per_block = 0
        for i in range(8):
            for j in range(8):
                if (i == 0 and j == 0):
                    continue
                if i + j < threshold:
                    num_ac_per_block += 1
        ac_count = num_ac_per_block * blocks_h * blocks_w
        
        # Serialize DC Huffman dictionary
        dc_dict_bytes = pickle.dumps(huff_dict_dc)
        dc_dict_size = len(dc_dict_bytes)
        
        # Convert DC bitstream string to bytes
        dc_bits = len(bitstream_dc)
        dc_bytes_needed = (dc_bits + 7) // 8
        dc_bitstream_padded = bitstream_dc.ljust(dc_bytes_needed * 8, '0')
        dc_bitstream_bytes = bytes(int(dc_bitstream_padded[i:i+8], 2) for i in range(0, len(dc_bitstream_padded), 8))
        
        # Serialize AC Huffman dictionary
        ac_dict_bytes = pickle.dumps(huff_dict_ac)
        ac_dict_size = len(ac_dict_bytes)
        
        # Convert AC bitstream string to bytes
        ac_bits = len(bitstream_ac)
        ac_bytes_needed = (ac_bits + 7) // 8
        ac_bitstream_padded = bitstream_ac.ljust(ac_bytes_needed * 8, '0')
        ac_bitstream_bytes = bytes(int(ac_bitstream_padded[i:i+8], 2) for i in range(0, len(ac_bitstream_padded), 8))
        
        # Serialize AC inverse map
        ac_inverse_map_bytes = pickle.dumps(ac_inverse_map)
        ac_inverse_map_size = len(ac_inverse_map_bytes)
        
        # Write DC data
        f.write(struct.pack('I', dc_count))
        f.write(struct.pack('I', dc_dict_size))
        f.write(dc_dict_bytes)
        f.write(struct.pack('I', len(dc_bitstream_bytes)))
        f.write(struct.pack('I', dc_bits))
        f.write(dc_bitstream_bytes)
        
        # Write AC data
        f.write(struct.pack('I', ac_count))
        f.write(struct.pack('I', ac_dict_size))
        f.write(ac_dict_bytes)
        f.write(struct.pack('I', len(ac_bitstream_bytes)))
        f.write(struct.pack('I', ac_bits))
        f.write(ac_bitstream_bytes)
        
        # Write AC inverse map
        f.write(struct.pack('I', ac_inverse_map_size))
        f.write(ac_inverse_map_bytes)
    
    return f.getvalue()
    

def process_and_save(folder_path="q1"):
    # Check if folder exists
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' not found.")
        return

    # Create a directory for outputs in the main folder (not inside input folder)
    output_dir = "q1_results"
    os.makedirs(output_dir, exist_ok=True)

    # Find all *_rgb.png files in the input folder
    search_pattern = os.path.join(folder_path, "*_rgb.png")
    files = glob.glob(search_pattern)
    files.sort()  # Sort for consistent processing order

    if not files:
        print(f"No *_rgb.png images found in '{folder_path}'. Check your folder path.")
        return

    # Define parameters to test (e.g., Quantization threshold)
    params = [8]  # Default threshold value
    
    # Store statistics for each image
    all_stats = []

    for img_path in files:
        print(f"\nProcessing File: {img_path}")
        
        # Read the image
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Could not read {img_path}")
            continue

        height, width, channels = img.shape
        base_name = os.path.basename(img_path).replace("_rgb.png", "")

        # Initialize stats dictionary
        stats = {
            'image_name': base_name,
            'mse': 0.0,
            'bitwise_compression_ratio': 0.0,
            'file_compression_ratio': 0.0,
            'yoff_file_size': 0,
            'png_file_size': 0
        }

        for param in params:
            print(f"--- Testing Parameter: threshold={param} ---")
        
        # 1. MAPPER
            map_out = mapper_algorithm(img, threshold=param)
        # Save intermediate mapper output (as data, not image)
            mapper_npy_path = os.path.join(output_dir, f"{base_name}_mapper_out.npy")
            np.save(mapper_npy_path, map_out)
            print(f"Saved mapper output to: {mapper_npy_path}")
        
        # 2. QUANTIZER
            quant_out = quantizer_algorithm(map_out, q_step=param, num_ac_codes=32)
        # Save intermediate quantizer output
            quantizer_npy_path = os.path.join(output_dir, f"{base_name}_q{param}_quant_out.npy")
            np.save(quantizer_npy_path, quant_out)
            print(f"Saved quantizer output to: {quantizer_npy_path}")
        
        # 3. ENCODER
            stream = encoder_algorithm(quant_out, num_ac_codes=32)
            # Save encoded stream (YOFF file)
            yoff_path = os.path.join(output_dir, f"{base_name}_q{param}.yoff")
            with open(yoff_path, "wb") as f:
                f.write(stream)
            
            # Calculate compression ratios
            yoff_file_size = os.path.getsize(yoff_path)
            yoff_bits = yoff_file_size * 8
            original_image_bits = height * width * channels * 8
            bitwise_compression_ratio = original_image_bits / yoff_bits if yoff_bits > 0 else 0
            
            png_file_size = os.path.getsize(img_path)
            file_compression_ratio = png_file_size / yoff_file_size if yoff_file_size > 0 else 0
            
            print(f"\nCompressed data saved to: {yoff_path}")
            print(f"Bit-wise compression ratio: {bitwise_compression_ratio:.2f}:1 ({original_image_bits:,} bits -> {yoff_bits:,} bits)")
            print(f"File compression ratio: {file_compression_ratio:.2f}:1 ({png_file_size:,} bytes -> {yoff_file_size:,} bytes)")

            # 4. RECONSTRUCTION from YOFF file
            recon_img = reconstruction_algorithm(yoff_path)
            
            # Save Final Reconstructed Image
            save_path = os.path.join(output_dir, f"{base_name}_q{param}_recon.png")
            cv2.imwrite(save_path, recon_img)
            print(f"Saved reconstruction to: {save_path}")
            
            # Calculate MSE
            mse = calculate_mse(img_path, save_path)
            print(f"MSE: {mse:.2f}")
            
            # Store statistics
            stats['mse'] = mse
            stats['bitwise_compression_ratio'] = bitwise_compression_ratio
            stats['file_compression_ratio'] = file_compression_ratio
            stats['yoff_file_size'] = yoff_file_size
            stats['png_file_size'] = png_file_size
        
        all_stats.append(stats)
    
    # Print statistics table
    print(f"\n{'='*100}")
    print("COMPRESSION STATISTICS TABLE")
    print(f"{'='*100}")
    print(f"{'Image':<15} {'MSE':<12} {'Bit-wise CR':<18} {'File CR (PNG/YOFF)':<22} {'PNG Size':<15} {'YOFF Size':<15}")
    print(f"{'-'*100}")
    
    for stats in all_stats:
        print(f"{stats['image_name']:<15} "
              f"{stats['mse']:>10.2f}  "
              f"{stats['bitwise_compression_ratio']:>6.2f}:1{'':<10} "
              f"{stats['file_compression_ratio']:>6.2f}:1{'':<14} "
              f"{stats['png_file_size']:>12,}  "
              f"{stats['yoff_file_size']:>12,}")
    
    print(f"{'='*100}")
    if all_stats:
        avg_mse = sum(s['mse'] for s in all_stats) / len(all_stats)
        avg_bitwise_cr = sum(s['bitwise_compression_ratio'] for s in all_stats) / len(all_stats)
        avg_file_cr = sum(s['file_compression_ratio'] for s in all_stats) / len(all_stats)
        print(f"\nSummary:")
        print(f"  Average MSE: {avg_mse:.2f}")
        print(f"  Average Bit-wise Compression Ratio: {avg_bitwise_cr:.2f}:1")
        print(f"  Average File Compression Ratio: {avg_file_cr:.2f}:1")

if __name__ == "__main__":
    # Use "input" folder if it exists, otherwise use "q1"
    if os.path.exists("input"):
        process_and_save("input")
    else:
        process_and_save("q1")

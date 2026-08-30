import numpy as np

# 1. Open the file safely using a context manager
with np.load("td_lambda_inventory.npz") as data:
    
    # 2. List all array names stored in the file
    print("Available arrays:", data.files)
    
    # 3. Access a specific array using its key name
    # (Replace 'arr_0' with an actual key from the printed list above)
    if len(data.files) > 0:
        first_key = data.files[0]
        array_data = data[first_key]
        
        # 4. View properties and contents
        print(f"\nArray '{first_key}' shape:", array_data.shape)
        print(f"Array '{first_key}' data type:", array_data.dtype)
        print("Data preview:\n", array_data)

from findPuzzle import find_puzzle
import os


base_path = os.path.join("..", "Research and References", "Presentation Images")

if not os.path.exists(base_path):
    raise FileNotFoundError(f"The directory {base_path} does not exist.")

success_counter = 0
cell_counter = 0

for file_name in os.listdir(base_path):
    file_path = os.path.join(base_path, file_name)
    
    if os.path.isfile(file_path):
        print(f"Processing {file_name}")

        result = find_puzzle(file_path, file_name)
        
        print(result)

        success_counter = success_counter + 1 if result == 0 else success_counter
        cell_counter = cell_counter + result


print(f"Percent properly segmented: {success_counter / len(os.listdir(base_path)) * 100} \nPercent cells properly labeled: {100 - cell_counter / (len(os.listdir(base_path)) * 81) * 100}")

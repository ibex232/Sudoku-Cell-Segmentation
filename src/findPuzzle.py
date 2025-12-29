import os
import cv2
import numpy as np
from skimage.segmentation import clear_border
import matplotlib.pyplot as plt

#Gathered from https://pyimagesearch.com/2014/08/25/4-point-opencv-getperspective-transform-example/
def order_points(pts):
	# initialzie a list of coordinates that will be ordered
	# such that the first entry in the list is the top-left,
	# the second entry is the top-right, the third is the
	# bottom-right, and the fourth is the bottom-left
	rect = np.zeros((4, 2), dtype = "float32")
	# the top-left point will have the smallest sum, whereas
	# the bottom-right point will have the largest sum
	s = pts.sum(axis = 1)
	rect[0] = pts[np.argmin(s)]
	rect[2] = pts[np.argmax(s)]
	# now, compute the difference between the points, the
	# top-right point will have the smallest difference,
	# whereas the bottom-left will have the largest difference
	diff = np.diff(pts, axis = 1)
	rect[1] = pts[np.argmin(diff)]
	rect[3] = pts[np.argmax(diff)]
	# return the ordered coordinates
	return rect

def four_point_transform(image, pts):
	# obtain a consistent order of the points and unpack them
	# individually
	rect = order_points(pts)
	(tl, tr, br, bl) = rect
	# compute the width of the new image, which will be the
	# maximum distance between bottom-right and bottom-left
	# x-coordiates or the top-right and top-left x-coordinates
	widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
	widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
	maxWidth = max(int(widthA), int(widthB))
	# compute the height of the new image, which will be the
	# maximum distance between the top-right and bottom-right
	# y-coordinates or the top-left and bottom-left y-coordinates
	heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
	heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
	maxHeight = max(int(heightA), int(heightB))
	# now that we have the dimensions of the new image, construct
	# the set of destination points to obtain a "birds eye view",
	# (i.e. top-down view) of the image, again specifying points
	# in the top-left, top-right, bottom-right, and bottom-left
	# order
	dst = np.array([
		[0, 0],
		[maxWidth - 1, 0],
		[maxWidth - 1, maxHeight - 1],
		[0, maxHeight - 1]], dtype = "float32")
	# compute the perspective transform matrix and then apply it
	M = cv2.getPerspectiveTransform(rect, dst)
	warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
	# return the warped image
	return warped

#Performs adaptive thresholding over target image
def threshold_image(img, kernel_size = 9, thresh_block_size =  57, thresh_c = 5, thresh_type=cv2.ADAPTIVE_THRESH_GAUSSIAN_C):
    gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    normalized_image = cv2.normalize(gray_image, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    blurred_image = cv2.GaussianBlur(normalized_image, (kernel_size, kernel_size), 0)

    thresh_image = cv2.adaptiveThreshold(blurred_image, 255,
	thresh_type, cv2.THRESH_BINARY_INV, thresh_block_size, thresh_c)

    return thresh_image


#Finds the outline of a sudoku puzzle in given image and returns it
def find_outline(thresh_image):
    puzzle_contours, _ = cv2.findContours(thresh_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    puzzle_contours = sorted(puzzle_contours, key=cv2.contourArea, reverse=True)

    outline_contour = None

    for contour in puzzle_contours:
        approximatedPolygon = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True) #Approximate polygon based on contour perimeter

        if len(approximatedPolygon) == 4: #If polygon has four sides it is likely our outline, first (largest) one found is main outline
            outline_contour = approximatedPolygon
            break

    return outline_contour, contour

#Warps sudoku puzzle based on the outline found
def get_warped_image(thresh_image, img):
    outline_contour, returned_contour = find_outline(thresh_image)

    warped_image = four_point_transform(img, outline_contour.reshape(4, 2))
    return warped_image, returned_contour

#Performs very strong sharpening and then global thresholding over target image
def global_threshold(img, thresh_boundary=3):
    gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    normalized_image = cv2.normalize(gray_image, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    thresh_image = normalized_image.copy()
    blurred_image = thresh_image.copy()

    blurred_image = cv2.GaussianBlur(blurred_image, (125, 125), sigmaX=100)

    thresh_image = cv2.subtract(normalized_image, blurred_image)

    thresh_image = cv2.normalize(thresh_image, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    _, thresh_image = cv2.threshold(thresh_image, thresh_boundary, 255, cv2.THRESH_BINARY)

    return thresh_image

#Creates a 1-pixel wide white border around image
def add_white_border(binary_image):
    bordered_image = cv2.copyMakeBorder(
        binary_image,
        1, 1, 1, 1,
        cv2.BORDER_CONSTANT,
        value=255
    )

    return bordered_image


#Main function called
def find_puzzle(input_filepath, input_filename):
    image = cv2.imread(input_filepath) 

    thresh_image = threshold_image(image)

    puzzle, outline_contour = get_warped_image(thresh_image, image)

    puzzle_outline = image.copy()
    cv2.drawContours(puzzle_outline, outline_contour, -1, (0, 0, 255), 9)

    thresh_puzzle = global_threshold(puzzle)

    thresh_puzzle = cv2.bitwise_not(thresh_puzzle)

    thresh_puzzle = add_white_border(thresh_puzzle)

    box_contours, _ = cv2.findContours(thresh_puzzle, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contourTesting = puzzle.copy()
    cv2.drawContours(contourTesting, box_contours, -1, (255, 0, 0), 3)

    canny_contours, _ = cv2.findContours(thresh_puzzle, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    final_contours = []
    contour_thresh_values = (165,48) #low / high bounds 165,48
    for contour in canny_contours:
        hull = cv2.convexHull(contour)
        rect = cv2.boundingRect(hull)
        x, y, w, h = rect

        #Define the points of the bounding rectangle
        bounding_quadrilateral = np.array([
            [x, y],  #Top-left
            [x + w, y],  #Top-right
            [x + w, y + h],  #Bottom-right
            [x, y + h]  #Bottom-left
        ], dtype=np.int32)


        contour_area = w * h
        if contour_area == 0:
            continue

        puzzle_w = thresh_puzzle.shape[0]
        puzzle_h = thresh_puzzle.shape[1]
        area_scale = puzzle_w * puzzle_h
        scaled_area = area_scale / contour_area

        if scaled_area > contour_thresh_values[1] and scaled_area < contour_thresh_values[0] and w <= puzzle_w//4 and h <= puzzle_h//4:
            final_contours.append(bounding_quadrilateral)

    numbers_threshold_image = threshold_image(puzzle, thresh_block_size=17, thresh_c=9)

    cv2.polylines(numbers_threshold_image, final_contours, isClosed=True, color=(0, 255, 0), thickness=2)
    
    boxes = [cv2.boundingRect(cnt) for cnt in final_contours]
    boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
    cell_images = [thresh_puzzle[y:y+h, x:x+w] for (x, y, w, h) in boxes]

    cell_visualization = puzzle.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(cell_visualization, (x, y), (x + w, y + h), (255, 0, 0), 2)

    output_folder = f"{input_filename}"
    os.makedirs(output_folder, exist_ok=True)

    segmented_output_path = os.path.join(output_folder, f"Segmented.jpg")
    cv2.imwrite(segmented_output_path, cell_visualization)

    puzzle_output_path = os.path.join(output_folder, f"Puzzle.jpg")
    cv2.imwrite(puzzle_output_path, puzzle)
    
    outline_output_path = os.path.join(output_folder, f"Puzzle_outline.jpg")
    cv2.imwrite(outline_output_path, puzzle_outline)
    
    cell_output_folder = f"Cells"
    os.makedirs(os.path.join(output_folder, cell_output_folder), exist_ok=True)
    for i, cell_image in enumerate(cell_images):
        cell_image = clear_border(cell_image)

        output_path = os.path.join(output_folder, cell_output_folder, f"Cell{i}.jpg")
        cv2.imwrite(output_path, cell_image)
    

    if(len(cell_images) == 81):
        return 0
    else:
        return abs(len(cell_images) - 81)

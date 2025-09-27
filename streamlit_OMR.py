import streamlit as st
import pandas as pd
import numpy as np
import cv2
from PIL import Image
import io

# -----------------------
# Utility Functions
# -----------------------

def load_answer_key(file):
    """Load correct answers from CSV or JSON"""
    try:
        if file.name.endswith(".csv"):
            df = pd.read_csv(file)
        elif file.name.endswith(".json"):
            df = pd.read_json(file)
        else:
            st.error("Please upload a CSV or JSON file for the answer key")
            return None
        
        # Validate required columns
        if "Answer" not in df.columns:
            st.error("Answer key must have an 'Answer' column")
            return None
            
        return df
    except Exception as e:
        st.error(f"Error loading answer key: {str(e)}")
        return None

def preprocess_image(image):
    """Preprocess the image for better bubble detection"""
    # Convert PIL Image to OpenCV format
    opencv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    # Convert to grayscale
    gray = cv2.cvtColor(opencv_image, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Apply adaptive thresholding
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    
    return thresh, gray

def find_bubble_contours(thresh_image):
    """Find all circular contours that could be bubbles"""
    # Find contours
    contours, _ = cv2.findContours(thresh_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    bubble_contours = []
    
    for contour in contours:
        # Calculate area and perimeter
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        # Filter based on area (adjust these values based on your OMR sheet)
        if area < 50 or area > 500:
            continue
            
        # Check if contour is roughly circular
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            if circularity > 0.5:  # Adjust this threshold as needed
                bubble_contours.append(contour)
    
    return bubble_contours

def group_bubbles_by_questions(bubble_contours, num_questions=25):
    """Group bubbles by question rows"""
    if not bubble_contours:
        return {}
    
    # Get centers of all bubbles
    bubble_centers = []
    for contour in bubble_contours:
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            bubble_centers.append((cx, cy, contour))
    
    if not bubble_centers:
        return {}
    
    # Sort by y-coordinate (top to bottom)
    bubble_centers.sort(key=lambda x: x[1])
    
    # Group by rows (questions)
    questions = {}
    current_y = bubble_centers[0][1]
    row_tolerance = 30  # Adjust based on your OMR sheet spacing
    current_row = []
    question_num = 1
    
    for cx, cy, contour in bubble_centers:
        if abs(cy - current_y) <= row_tolerance:
            current_row.append((cx, cy, contour))
        else:
            # Process current row
            if current_row and question_num <= num_questions:
                # Sort current row by x-coordinate (left to right)
                current_row.sort(key=lambda x: x[0])
                questions[question_num] = current_row
                question_num += 1
            
            # Start new row
            current_row = [(cx, cy, contour)]
            current_y = cy
    
    # Don't forget the last row
    if current_row and question_num <= num_questions:
        current_row.sort(key=lambda x: x[0])
        questions[question_num] = current_row
    
    return questions

def detect_filled_bubbles(thresh_image, questions_dict):
    """Detect which bubbles are filled for each question"""
    student_answers = {}
    options = ['A', 'B', 'C', 'D']
    
    for q_num, bubbles in questions_dict.items():
        if len(bubbles) != 4:  # Should have exactly 4 options
            student_answers[q_num] = None
            continue
        
        max_filled_ratio = 0
        selected_option = None
        
        for i, (cx, cy, contour) in enumerate(bubbles):
            # Create a mask for this bubble
            mask = np.zeros(thresh_image.shape, dtype=np.uint8)
            cv2.fillPoly(mask, [contour], 255)
            
            # Calculate how much of the bubble is filled
            bubble_pixels = cv2.countNonZero(mask)
            filled_pixels = cv2.countNonZero(cv2.bitwise_and(thresh_image, mask))
            
            if bubble_pixels > 0:
                filled_ratio = filled_pixels / bubble_pixels
                
                # If this bubble is more filled than threshold and more than previous bubbles
                if filled_ratio > 0.3 and filled_ratio > max_filled_ratio:  # Adjust threshold as needed
                    max_filled_ratio = filled_ratio
                    selected_option = options[i] if i < len(options) else None
        
        student_answers[q_num] = selected_option
    
    return student_answers

def detect_answers_from_image(uploaded_image, num_questions=25):
    """
    Main function to detect answers from OMR sheet image
    """
    try:
        # Preprocess image
        thresh_image, gray = preprocess_image(uploaded_image)
        
        # Find bubble contours
        bubble_contours = find_bubble_contours(thresh_image)
        
        if not bubble_contours:
            st.warning("No bubbles detected in the image. Please ensure the image is clear and properly scanned.")
            return [None] * num_questions
        
        # Group bubbles by questions
        questions_dict = group_bubbles_by_questions(bubble_contours, num_questions)
        
        if not questions_dict:
            st.warning("Could not group bubbles into questions. Please check image quality.")
            return [None] * num_questions
        
        # Detect filled bubbles
        student_answers_dict = detect_filled_bubbles(thresh_image, questions_dict)
        
        # Convert to list format
        student_answers = []
        for i in range(1, num_questions + 1):
            student_answers.append(student_answers_dict.get(i, None))
        
        # Display detection info
        st.info(f"Detected {len(questions_dict)} question rows with bubbles")
        
        return student_answers
        
    except Exception as e:
        st.error(f"Error processing image: {str(e)}")
        return [None] * num_questions

def evaluate(student_answers, correct_answers):
    """Evaluate student score"""
    total_score = 0
    details = []

    for i, (stud, corr) in enumerate(zip(student_answers, correct_answers)):
        if stud == corr:
            marks = 4
            result = "Correct"
        elif stud is None:
            marks = 0
            result = "Not Attempted"
        else:
            marks = -1
            result = "Wrong"

        total_score += marks
        details.append([f"Q{i+1}", corr, stud if stud else "-", result, marks])

    result_df = pd.DataFrame(details, columns=["Question", "Correct", "Student", "Result", "Marks"])
    return total_score, result_df

def create_detection_visualization(image, student_answers):
    """Create a visualization showing detected answers"""
    # Convert PIL to OpenCV
    opencv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    # Add text annotations showing detected answers
    font = cv2.FONT_HERSHEY_SIMPLEX
    y_offset = 30
    
    for i, answer in enumerate(student_answers[:10]):  # Show first 10 for visualization
        text = f"Q{i+1}: {answer if answer else 'Not detected'}"
        cv2.putText(opencv_image, text, (10, y_offset), font, 0.6, (0, 255, 0), 2)
        y_offset += 25
    
    # Convert back to PIL for Streamlit
    return Image.fromarray(cv2.cvtColor(opencv_image, cv2.COLOR_BGR2RGB))

# -----------------------
# Streamlit UI
# -----------------------
st.set_page_config(page_title="OMR Scoring App", layout="wide")

st.title("📄 Maths-Jee Forum Scoring System")
st.markdown("Upload your answer key and student's filled OMR sheet to automatically score the exam.")

# Sidebar for configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    num_questions = st.number_input("Number of Questions", min_value=1, max_value=100, value=25)
    detection_threshold = st.slider("Fill Detection Threshold", 0.1, 0.8, 0.3, 0.1, 
                                  help="Lower values detect lighter fills, higher values need darker fills")

# Step 1: Upload Answer Key
st.header("Step 1: Upload Answer Key")
answer_key_file = st.file_uploader("Upload Answer Key (CSV/JSON)", type=["csv", "json"])

if answer_key_file:
    answer_key = load_answer_key(answer_key_file)
    if answer_key is not None:
        st.success("Answer key loaded successfully ✅")
        
        # Display answer key in a more compact format
        with st.expander("View Answer Key", expanded=False):
            st.dataframe(answer_key, use_container_width=True)

        # Step 2: Upload Student OMR
        st.header("Step 2: Upload Student OMR Sheet")
        uploaded_image = st.file_uploader("Upload Student OMR Sheet (Image)", type=["png", "jpg", "jpeg"])

        if uploaded_image:
            image = Image.open(uploaded_image)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Original Image")
                st.image(image, caption="Uploaded Student OMR", use_column_width=True)

            with st.spinner("Detecting filled bubbles..."):
                # Step 3: Detect student answers
                student_answers = detect_answers_from_image(uploaded_image, num_questions)

                # Convert answer key into list (assumes column 'Answer' exists)
                correct_answers = answer_key["Answer"].tolist()[:num_questions]
                
                # Ensure lists are same length
                if len(student_answers) != len(correct_answers):
                    st.warning(f"Mismatch: Detected {len(student_answers)} answers but answer key has {len(correct_answers)} questions")
                    min_len = min(len(student_answers), len(correct_answers))
                    student_answers = student_answers[:min_len]
                    correct_answers = correct_answers[:min_len]

                # Step 4: Evaluate
                total_score, result_df = evaluate(student_answers, correct_answers)

            with col2:
                st.subheader("Detection Preview")
                preview_image = create_detection_visualization(image, student_answers)
                st.image(preview_image, caption="Detection Preview (First 10 Questions)", use_column_width=True)

            # Results
            st.header("📊 Evaluation Results")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Score", f"{total_score}")
            with col2:
                max_score = len(correct_answers) * 4
                st.metric("Maximum Possible", f"{max_score}")
            with col3:
                percentage = (total_score / max_score * 100) if max_score > 0 else 0
                st.metric("Percentage", f"{percentage:.1f}%")
            with col4:
                attempted = sum(1 for ans in student_answers if ans is not None)
                st.metric("Attempted", f"{attempted}/{len(correct_answers)}")

            # Detailed results
            st.subheader("Detailed Results")
            
            # Color coding for results
            def color_result(val):
                if val == "Correct":
                    return "background-color: #d4edda"
                elif val == "Wrong":
                    return "background-color: #f8d7da"
                elif val == "Not Attempted":
                    return "background-color: #fff3cd"
                return ""

            styled_df = result_df.style.applymap(color_result, subset=['Result'])
            st.dataframe(styled_df, use_container_width=True)

            # Download results
            csv = result_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv,
                file_name="omr_results.csv",
                mime="text/csv"
            )

else:
    st.info("👆 Please upload an answer key CSV file to get started.")

# Instructions
with st.expander("📋 Instructions", expanded=False):
    st.markdown("""
    **How to use this OMR Scoring System:**
    
    1. **Prepare Answer Key**: Create a CSV file with columns 'Question' and 'Answer'
       ```
       Question,Answer
       Q1,A
       Q2,B
       Q3,C
       ...
       ```
    
    2. **Scan OMR Sheet**: Take a clear, well-lit photo or scan of the filled OMR sheet
       - Ensure the image is not rotated
       - Good contrast between filled and unfilled bubbles
       - Avoid shadows and glare
    
    3. **Upload Files**: Upload both the answer key and OMR image
    
    4. **Review Results**: Check the detection preview and adjust threshold if needed
    
    **Scoring System:**
    - Correct Answer: +4 marks
    - Wrong Answer: -1 mark  
    - Not Attempted: 0 marks
    
    **Tips for better detection:**
    - Use dark pen/pencil to fill bubbles completely
    - Scan in high resolution (300 DPI recommended)
    - Ensure good lighting when taking photos
    - Keep the OMR sheet flat and aligned
    """)
import cv2
import os

VIDEO_ROOT = "data"
OUTPUT_ROOT = "Frames"
FPS_EXTRACT = 1

classe ={
    "Ai Animals" : "fake" ,
    "Real Animals" : "real" 
    }

def extract_frames_from_video(video_path, output_folder):
    video =  cv2.VideoCapture(video_path)
    Nbre_fps = int(video.get(cv2.CAP_PROP_FPS))

    if Nbre_fps == 0:
        print(f"Erreur lors de l'ouverture de la vidéo : {video_path}")
        return
    
    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = video.read()
        if not ret:
            break
        if frame_count % Nbre_fps == 0:
            frame_name = f"frame_{saved_count}.jpg"
            frame_path = os.path.join(output_folder, frame_name)
            cv2.imwrite(frame_path, frame)
            saved_count += 1
        frame_count += 1
    video.release()

def main():
    for typeVideo in classe:
        input_folder = os.path.join(VIDEO_ROOT, typeVideo)
        Output_PATH = classe[typeVideo]
        for animal in os.listdir(input_folder):
            anima_input_path = os.path.join(input_folder, animal)
            animal_output_path = os.path.join(OUTPUT_ROOT, Output_PATH, animal)
            os.makedirs(animal_output_path, exist_ok=True)
            for video_file in os.listdir(anima_input_path):
                if video_file.endswith((".mp4")):
                    video_path = os.path.join(anima_input_path, video_file)
                    print(f"▶ Extraction : {video_path}")
                    extract_frames_from_video(video_path, animal_output_path)


if __name__ == "__main__":   
    main()                      




    
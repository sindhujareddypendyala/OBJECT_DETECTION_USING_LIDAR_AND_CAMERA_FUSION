# Real-Time Object Detection Using LiDAR and Camera Fusion for Autonomous Driving Safety 

An advanced real-time autonomous driving safety system that combines **LiDAR sensor data** and **camera-based object detection** using **YOLOv8** for accurate environment perception and obstacle detection.

This project performs:
- Real-time object detection
- Distance estimation
- LiDAR clustering
- Sensor fusion
- Bird’s Eye View (BEV) visualization
- Autonomous driving safety monitoring



## 📌 Features

✅ Real-time object detection using YOLOv8  
✅ LiDAR and camera sensor fusion  
✅ Distance estimation for detected objects  
✅ Bird's Eye View (BEV) radar visualization  
✅ Real-time safety alert system  
✅ Object classification and tracking  
✅ visualization  
✅ Supports both real and simulated LiDAR data  
✅ FPS monitoring and recording support  

---

## 🛠️ Technologies Used

- Python
- OpenCV
- NumPy
- YOLOv8 (Ultralytics)
- Pandas
- Scikit-learn
- DBSCAN Clustering
- Computer Vision
- Sensor Fusion

---

## 📂 Project Structure

Real-Time-Object-Detection/

 main.py
 
 lidar_with_pose.csv
 
 screenshots/
 outputs/
 
 yolov8n.pt
 
 README.md



## 📡 System Workflow

1. Capture live video from webcam
2. Detect objects using YOLOv8
3. Load LiDAR scan data
4. Cluster LiDAR points using DBSCAN
5. Fuse LiDAR and camera detections
6. Estimate object distance
7. Display safety alerts and BEV radar



## 🎯 Applications

- Autonomous Vehicles
- Advanced Driver Assistance Systems (ADAS)
- Smart Surveillance
- Robotics
- Collision Avoidance Systems
- Intelligent Transportation Systems


## 📊 Key Concepts

- Sensor Fusion
- Object Detection
- Distance Estimation
- LiDAR Point Cloud Processing
- Bird’s Eye View Mapping
- Real-Time Computer Vision



## 🚨 Safety Zones

 Zone -->  Distance 

 Critical --  <1.5m 
 
 Warning --  <3.0m 
 
 Caution --  <5.5m 



## 📸 Output 

- Object Bounding Boxes
- Distance Labels
- Radar Visualization
- FPS Counter
- Safety Warning Alerts
- Real-Time Detection HUD



## 📚 Research Area

This project belongs to the fields of:
- Artificial Intelligence
- Machine Learning
- Computer Vision
- Autonomous Driving
- Robotics
- Sensor Fusion Systems



## Author

*Sindhuja Pendyala* 
B.Tech Data Science Student


## Future Enhancements

- Real-time LiDAR hardware integration
- Lane detection
- Traffic sign recognition
- Multi-object tracking
- Depth estimation using stereo vision
- Autonomous vehicle simulation





## ⭐ If You Like This Project

Give this repository a ⭐ on GitHub and support the project!

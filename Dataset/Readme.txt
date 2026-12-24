README - GPS-based Air Quality Dataset
======================================

Overview:
---------

This folder contains detailed datasets of GPS-enabled Air quality monitors deployed on BVRIT college buses. Data is categorized by individual buses, time periods (morning/evening), and a full combined dataset:


Folder Structure:
-----------------
Bus_Dataset/
├── Individual_Bus_Datasets/
│   ├── Bus_1B_FinalData.xlsx
│   ├── Bus_1M_FinalData.xlsx
│   ├── Bus_5L_FinalData.xlsx
│   └── Bus_6S_FinalData.xlsx
│
├── All_Buses_Morning_Evening_Dataset/
│   ├── All_Buses_MorningData.xlsx
│   └── All_Buses_EveningData.xlsx
│
├── All_Buses_Combined_Dataset/
│   └── All_Buses_FinalData.xlsx
│
└── README.txt


Folder Descriptions:
--------------------
1. Individual_Bus_Datasets/
   - Final datasets for each individual bus routes (1B, 1M, 5L, 6S).

2. All_Buses_Morning_Evening_Dataset/
   - Aggregated data for all buses, split into morning and evening data collection.

3. All_Buses_Combined_Dataset/
   - A combined file containing complete data for all buses.


Data Columns (Parameters):
--------------------------
- Datestamp           : Date of data recorded (YYYY-MM-DD)
- Timestamp           : Timestamp of the data (HH:MM:SS)
- CALIBRATED PM2.5    : Air quality measurement for PM2.5 (Calibrated using the reference device)
- CALIBRATED PM10     : Air quality measurement for PM10 (Calibrated using the reference device)
- RAW PM2.5           : Raw PM2.5 reading from the low-cost sensor
- RAW PM10            : Raw PM10 reading from the low-cost sensor
- Temperature (°C)    : Ambient temperature
- Humidity (%)        : Relative humidity 
- Latitude            : Geographic latitude of the bus at the time
- Longitude           : Geographic longitude of the bus at the time
- Speed               : Speed of the bus (in km/h)
- Bus Route           : Designated bus identifier (e.g., 1B, 1M)
- Hours               : Indicates time of day – either Morning or Evening
- Route               : Route name the bus is following

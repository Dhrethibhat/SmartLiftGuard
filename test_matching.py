from matching import match_detections_to_people

sample_detections = [

    {
        "model": "person",
        "track_id": 1,
        "box": [100, 50, 300, 450]
    },

    {
        "model": "student_id",
        "class_name": "student_id",
        "confidence": 0.95,
        "box": [150, 120, 190, 170]
    },

    {
        "model": "uniform",
        "class_name": "uniform",
        "confidence": 0.90,
        "box": [130, 200, 260, 350]
    },
    {
        "model": "third_year", 
        "class_name": "3rd_year", 
        "confidence": 0.95, 
        "box": [130, 250, 260, 350]
        }

]

result = match_detections_to_people(sample_detections)

for person in result:

    print("Person ID:", person["track_id"])
    print("Student ID:", person["student_id"])
    print("Uniform:", person["uniform"])
    print("Third Year Uniform:", person["third_year"])
    print("Lecturer ID:", person["lecturer_id"])
    print("Badge:", person["badge"])
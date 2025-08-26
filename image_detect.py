import torch
import plotly.graph_objects as go
import cv2

# Load YOLO model
model = torch.hub.load("ultralytics/yolov5", "yolov5s")  # replace with your trained model

# Degradable / Non-degradable mapping
label_status = {
    "bottle": "Non-degradable",
    "plastic": "Non-degradable",
    "paper": "Degradable",
    "banana": "Degradable",
    "can": "Non-degradable",
    "apple": "Degradable"
}

# Load image
img_path = "test.jpg"  # replace with your image
results = model(img_path)

# Get results in pandas dataframe
df = results.pandas().xyxy[0]

# Read image for display
img = cv2.imread(img_path)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Start Plotly figure
fig = go.Figure()

# Add image layer
fig.add_trace(go.Image(z=img_rgb))

# Add bounding boxes + hover labels
for i, row in df.iterrows():
    x1, y1, x2, y2 = map(int, [row['xmin'], row['ymin'], row['xmax'], row['ymax']])
    label = row['name']
    status = label_status.get(label, "Unknown")

    # Add rectangle for hover
    fig.add_shape(
        type="rect",
        x0=x1, y0=y1, x1=x2, y1=y2,
        line=dict(color="lime", width=3),
        fillcolor="rgba(0,0,0,0)",  # transparent
    )

    # Add invisible scatter point for hover text
    fig.add_trace(go.Scatter(
        x=[(x1 + x2) / 2],
        y=[(y1 + y2) / 2],
        mode="markers",
        marker_opacity=0,
        hovertext=f"{label} - {status}",
        hoverinfo="text"
    ))

# Flip Y axis (since Plotly image has origin at top-left)
fig.update_yaxes(autorange="reversed")

# Show
fig.show()

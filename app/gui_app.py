import sys
import cv2
from ultralytics import YOLO
from PyQt5.QtWidgets import QApplication, QLabel, QPushButton, QFileDialog, QWidget, QVBoxLayout
from PyQt5.QtGui import QPixmap, QImage


class DefectDetector(QWidget):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Industrial Defect Detector")
        self.setGeometry(100, 100, 800, 600)

        # 加载模型
        print("Loading model...")
        self.model = YOLO("runs/detect/v8s_final_50epochs/weights/best.pt")
        print("Model loaded")

        self.image_label = QLabel("选择一张图片")

        self.button = QPushButton("打开图片")
        self.button.clicked.connect(self.open_image)

        layout = QVBoxLayout()
        layout.addWidget(self.image_label)
        layout.addWidget(self.button)

        self.setLayout(layout)

    def open_image(self):

        file_path, _ = QFileDialog.getOpenFileName(self, "Open Image")

        if file_path:

            img = cv2.imread(file_path)

            results = self.model(img)

            result_img = results[0].plot()

            result_img = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

            h, w, ch = result_img.shape

            bytes_per_line = ch * w

            qimg = QImage(result_img.data, w, h, bytes_per_line, QImage.Format_RGB888)

            pixmap = QPixmap.fromImage(qimg)

            self.image_label.setPixmap(pixmap)


if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = DefectDetector()

    window.show()

    sys.exit(app.exec_())
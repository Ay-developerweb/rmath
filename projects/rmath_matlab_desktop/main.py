import sys
import math
from pathlib import Path

try:
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QAction
    from PyQt6.QtWidgets import (
        QApplication,
        QFileDialog,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QSplitter,
        QTableWidget,
        QTableWidgetItem,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
except Exception as e:
    print('PyQt6 or matplotlib not installed. Please install requirements listed in requirements.txt')
    raise

from rmath import Array, Vector
from rmath import stats as rm_stats


class RMathDesktop(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('RMath MATLAB-like Desktop')
        self.setMinimumSize(1100, 720)

        self.matrix_widget = QTableWidget(6, 6)
        self.matrix_widget.setHorizontalHeaderLabels([f'C{i+1}' for i in range(6)])
        self.matrix_widget.setVerticalHeaderLabels([f'R{i+1}' for i in range(6)])
        self._set_default_matrix()

        self.script_editor = QTextEdit()
        self.script_editor.setPlainText(self._default_script())
        self.output_console = QTextEdit()
        self.output_console.setReadOnly(True)

        self.figure = Figure(figsize=(6, 4), tight_layout=True)
        self.canvas = FigureCanvas(self.figure)

        self._build_ui()
        self._build_menu()

    def _build_ui(self):
        left_layout = QVBoxLayout()
        left_layout.addWidget(QLabel('Matrix Editor'))
        left_layout.addWidget(self.matrix_widget)

        matrix_actions = QHBoxLayout()
        load_button = QPushButton('Load CSV')
        load_button.clicked.connect(self.load_matrix)
        clear_button = QPushButton('Clear Matrix')
        clear_button.clicked.connect(self.clear_matrix)
        matrix_actions.addWidget(load_button)
        matrix_actions.addWidget(clear_button)
        left_layout.addLayout(matrix_actions)

        left_panel = QWidget()
        left_panel.setLayout(left_layout)

        right_top_layout = QVBoxLayout()
        right_top_layout.addWidget(QLabel('Script Editor'))
        right_top_layout.addWidget(self.script_editor)

        run_button = QPushButton('Run Script')
        run_button.clicked.connect(self.run_script)
        right_top_layout.addWidget(run_button)

        right_top_panel = QWidget()
        right_top_panel.setLayout(right_top_layout)

        right_bottom_layout = QVBoxLayout()
        right_bottom_layout.addWidget(QLabel('Output Console'))
        right_bottom_layout.addWidget(self.output_console)
        right_bottom_panel = QWidget()
        right_bottom_panel.setLayout(right_bottom_layout)

        right_splitter = QSplitter(Qt.Orientation.Vertical)
        right_splitter.addWidget(right_top_panel)
        right_splitter.addWidget(right_bottom_panel)
        right_splitter.setSizes([360, 240])

        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        main_splitter.addWidget(left_panel)

        script_plot_panel = QWidget()
        script_plot_layout = QVBoxLayout()
        script_plot_layout.addWidget(right_splitter)
        script_plot_layout.addWidget(QLabel('Plot Output'))
        script_plot_layout.addWidget(self.canvas)
        script_plot_panel.setLayout(script_plot_layout)

        main_splitter.addWidget(script_plot_panel)
        main_splitter.setSizes([420, 700])

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.addWidget(main_splitter)
        self.setCentralWidget(container)

    def _build_menu(self):
        menu = self.menuBar()
        file_menu = menu.addMenu('File')

        open_action = QAction('Open CSV', self)
        open_action.triggered.connect(self.load_matrix)
        file_menu.addAction(open_action)

        save_action = QAction('Save CSV', self)
        save_action.triggered.connect(self.save_matrix)
        file_menu.addAction(save_action)

        file_menu.addSeparator()

        exit_action = QAction('Exit', self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

    def _set_default_matrix(self):
        defaults = [
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            [1.5, 3.0, 4.5, 6.0, 7.5, 9.0],
            [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
            [10.0, 8.0, 6.0, 4.0, 2.0, 0.0],
            [7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        ]
        for r, row in enumerate(defaults):
            for c, value in enumerate(row):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.matrix_widget.setItem(r, c, item)

    def load_matrix(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Open CSV Matrix', '', 'CSV Files (*.csv)')
        if not path:
            return

        try:
            loaded = Array.load_csv_with_header(path)
            if isinstance(loaded, tuple) and len(loaded) == 2:
                arr, headers = loaded
                data = arr.tolist()
            else:
                arr = loaded
                headers = [f'C{i+1}' for i in range(arr.ncols())]
                data = arr.tolist()

            self._fill_matrix(data, headers)
            self.output_console.append(f'Loaded matrix from {Path(path).name} using RMath')
        except Exception as exc:
            QMessageBox.warning(self, 'Load Error', f'RMath failed to load CSV: {exc}')

    def save_matrix(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Save Matrix as CSV', '', 'CSV Files (*.csv)')
        if not path:
            return

        try:
            arr = self._matrix_to_array()
            arr.save_csv(path, header=[self.matrix_widget.horizontalHeaderItem(i).text() for i in range(self.matrix_widget.columnCount())])
            self.output_console.append(f'Saved matrix to {Path(path).name}')
        except Exception as exc:
            QMessageBox.warning(self, 'Save Error', f'Unable to save matrix: {exc}')

    def _fill_matrix(self, data, headers=None):
        rows = len(data)
        cols = len(data[0]) if data else 0
        self.matrix_widget.setRowCount(rows)
        self.matrix_widget.setColumnCount(cols)

        if headers:
            self.matrix_widget.setHorizontalHeaderLabels(headers)
        else:
            self.matrix_widget.setHorizontalHeaderLabels([f'C{i+1}' for i in range(cols)])
        self.matrix_widget.setVerticalHeaderLabels([f'R{i+1}' for i in range(rows)])

        for r, row in enumerate(data):
            for c, value in enumerate(row):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.matrix_widget.setItem(r, c, item)

    def _matrix_to_array(self):
        rows = self.matrix_widget.rowCount()
        cols = self.matrix_widget.columnCount()
        data = []
        for r in range(rows):
            for c in range(cols):
                item = self.matrix_widget.item(r, c)
                try:
                    value = float(item.text()) if item else 0.0
                except ValueError:
                    value = 0.0
                data.append(value)
        return Array.from_list(data, [rows, cols])

    def _default_script(self):
        return (
            '# Example script:\n'
            '# Use `matrix` as the current RMath Array.\n'
            '# Available objects: Array, Vector, rm_stats\n\n'
            'arr = matrix\n'
            'mean_values = [rm_stats.mean(Vector(row)) for row in arr.to_list()]\n'
            'print(\'Row means:\', mean_values)\n'
            'corr = arr.correlation_matrix()\n'
            'print(\'Correlation matrix:\')\n'
            'print(corr.tolist())\n'
            'plot_data = [row[0] for row in arr.to_list()]\n'
            'plot(plot_data, label=\'Column 1\')\n'
        )

    def run_script(self):
        array_data = self._matrix_to_array()
        user_code = self.script_editor.toPlainText()
        environment = {
            'matrix': array_data,
            'Array': Array,
            'Vector': Vector,
            'rm_stats': rm_stats,
            'plot': self._plot,
            'print': self._console_print,
            'math': math,
        }

        self.output_console.clear()
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_title('Script Plot')
        ax.grid(True)

        try:
            exec(user_code, environment)
            self.canvas.draw()
            self.output_console.append('Script executed successfully.')
        except Exception as exc:
            self.output_console.append(f'Error: {exc}')

    def _console_print(self, *args, **kwargs):
        text = ' '.join(str(arg) for arg in args)
        self.output_console.append(text)

    def _plot(self, y, x=None, label=None):
        ax = self.figure.gca()
        if x is None:
            ax.plot(y, label=label)
        else:
            ax.plot(x, y, label=label)
        if label:
            ax.legend()

    def clear_matrix(self):
        self.matrix_widget.clearContents()
        self.matrix_widget.setRowCount(6)
        self.matrix_widget.setColumnCount(6)
        self.matrix_widget.setHorizontalHeaderLabels([f'C{i+1}' for i in range(6)])
        self.matrix_widget.setVerticalHeaderLabels([f'R{i+1}' for i in range(6)])
        self._set_default_matrix()


def main():
    app = QApplication(sys.argv)
    window = RMathDesktop()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()

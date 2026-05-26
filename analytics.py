import pandas as pd
import matplotlib.pyplot as plt


def create_chart(occupied, empty):

    labels = ["Occupied", "Empty"]
    values = [occupied, empty]

    fig, ax = plt.subplots()

    ax.pie(
        values,
        labels=labels,
        autopct="%1.1f%%"
    )

    return fig
class Statistics:
    def __init__(self):
        self.tn = 0
        self.tp = 0
        self.fn = 0
        self.fp = 0

    @property
    def pcc(self):
        """Percentage of Correct Classifications."""
        if self.total == 0:
            return 0
        return (self.tp + self.tn) / self.total

    @property
    def total(self):
        """Total number of pixels evaluated."""
        return self.tp + self.tn + self.fp + self.fn

    @property
    def true_negative_percent(self):
        """Percentage of true negatives."""
        if self.total == 0:
            return 0
        return self.tn / self.total

    @property
    def true_positive_percent(self):
        """Percentage of true positives."""
        if self.total == 0:
            return 0
        return self.tp / self.total

    @property
    def false_negative_percent(self):
        """Percentage of false negatives."""
        if self.total == 0:
            return 0
        return self.fn / self.total

    @property
    def false_positive_percent(self):
        """Percentage of false positives."""
        if self.total == 0:
            return 0
        return self.fp / self.total

    @property
    def precision(self):
        """Precision metric."""
        if self.tp + self.fp == 0:
            return 0
        return self.tp / (self.tp + self.fp)

    @property
    def recall(self):
        """Recall metric."""
        if self.tp + self.fn == 0:
            return 0
        return self.tp / (self.tp + self.fn)

    @property
    def f_score(self):
        """F-score metric."""
        if self.precision + self.recall == 0:
            return 0
        return 2 * self.precision * self.recall / (self.precision + self.recall)

    def add_frame(self, ground_truth, mask):
        """
        Update statistics based on ground truth and mask images.

        Args:
            ground_truth (numpy.ndarray): Ground truth image.
            mask (numpy.ndarray): Predicted mask image.
        """
        for i in range(ground_truth.shape[0]):
            for j in range(ground_truth.shape[1]):
                grounded = ground_truth[i, j]
                masked = mask[i, j]

                if grounded != 255 and grounded != 0:
                    if masked == 255:
                        self.tp += 1
                    elif masked == 0:
                        self.tn += 1
                    continue

                if grounded == 255:
                    if grounded == masked:
                        self.tp += 1
                    elif grounded != masked:
                        self.fn += 1
                    continue

                if grounded == 0:
                    if grounded == masked:
                        self.tn += 1
                    elif grounded != masked:
                        self.fp += 1
                    continue

    def __str__(self):
        """String representation of the statistics."""
        return (
            f"True Positive (TP): {self.tp}\n"
            f"True Negative (TN): {self.tn}\n"
            f"False Positive (FP): {self.fp}\n"
            f"False Negative (FN): {self.fn}\n"
            f"Total: {self.total}\n\n"
            f"TP%: {self.true_positive_percent:.4f}\n"
            f"TN%: {self.true_negative_percent:.4f}\n"
            f"FP%: {self.false_positive_percent:.4f}\n"
            f"FN%: {self.false_negative_percent:.4f}\n\n"
            f"Precision: {self.precision:.4f}\n"
            f"Recall: {self.recall:.4f}\n"
            f"F-Score: {self.f_score:.4f}\n"
            f"PCC: {self.pcc:.2%}"
        )

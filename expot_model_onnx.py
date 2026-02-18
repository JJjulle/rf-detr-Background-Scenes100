from rfdetr import RFDETRMedium

model = RFDETRMedium(pretrain_weights='rf-detr-medium.pth')

model.export()
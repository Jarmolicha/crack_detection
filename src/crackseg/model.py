import lightning as L
import segmentation_models_pytorch as smp
import torch
from torch import nn







class CrackSegModel(L.LightningModule):
    def __init__(self, arch: str = "Unet", encoder: str = "resnet34", lr: float = 3e-4):
        super().__init__()
        self.save_hyperparameters()                       # arch/encoder/lr trafią do checkpointu i logów

        smp_arch = {"DeepLabV3+": "DeepLabV3Plus"}.get(arch, arch)   # smp nie zna nazwy z plusem
        self.net = smp.create_model(smp_arch, encoder_name=encoder, encoder_weights="imagenet",
                                    in_channels=3, classes=1)
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True)   #strata Dice based on IoU
        self.bce = nn.BCEWithLogitsLoss() # strata Binarna entropia krzyżowa z logitów

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # FPN i DeepLabV3+ wymagają boków podzielnych przez 32 (UAV-CrackX ma 378x672); dopełniamy i przycinamy wynik.
        # Robimy to dla WSZYSTKICH architektur, żeby porównanie było uczciwe.
        h, w = x.shape[-2:]
        pad_h, pad_w = (-h) % 32, (-w) % 32
        if pad_h or pad_w:
            x = nn.functional.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return self.net(x)[..., :h, :w]

    def training_step(self, batch, batch_idx):
        img, mask = batch
        logits = self.net(img)
        loss = self.dice(logits, mask)+ self.bce(logits, mask)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss


    def _shared_eval(self, batch, stage: str):
        """Wspólna logika walidacji i testu - różni się tylko przedrostkiem metryk (val/ albo test/)."""
        img, mask = batch
        logits = self(img)
        loss = self.dice(logits, mask) + self.bce(logits, mask)

        tp, fp, fn, tn = smp.metrics.get_stats(logits.sigmoid(), mask.long(), mode="binary", threshold=0.5)
        self.log(f"{stage}/loss", loss, on_epoch=True, prog_bar=True)
        # Dice/IoU liczone ręcznie: obraz BEZ pęknięcia z pustą predykcją to 0/0 (NaN w smp), co zatruwa średnią z epoki
        # i zatrzymuje early stopping (~14% obrazów DeepCrack ma pustą maskę). Konwencja: puste/puste = 1.0.
        tp, fp, fn = tp.sum().float(), fp.sum().float(), fn.sum().float()
        d_dice, d_iou = 2 * tp + fp + fn, tp + fp + fn
        dice = torch.where(d_dice > 0, 2 * tp / d_dice.clamp(min=1), torch.ones_like(d_dice))
        iou = torch.where(d_iou > 0, tp / d_iou.clamp(min=1), torch.ones_like(d_iou))
        self.log(f"{stage}/dice", dice, on_epoch=True, prog_bar=True)
        self.log(f"{stage}/iou", iou, on_epoch=True)

    def validation_step(self, batch, batch_idx):
        self._shared_eval(batch, "val")

    def test_step(self, batch, batch_idx):
        self._shared_eval(batch, "test")

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)


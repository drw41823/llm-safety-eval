class ModelSwitch:
    def __init__(self, base_pair=None, lora_pair=None, active='base'):
        self.base_pair = base_pair
        self.lora_pair = lora_pair
        self.active = active

    def switch(self, mode: str):
        self.active = mode

    def get(self):
        if self.active == 'lora' and self.lora_pair:
            return self.lora_pair
        return self.base_pair
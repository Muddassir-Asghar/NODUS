@dataclass
class ProcessingConfig:
    mode: int = 1
    flag1: bool = True
    flag2: bool = True
    flag3: bool = True

def process_data(data: list, config: ProcessingConfig) -> list:
    # Early guard clause eliminates arrow anti-pattern
    if not (config.flag1 and config.flag2 and config.flag3):
        return []

    transforms = {
        1: lambda x: x * 2,
        2: lambda x: x + 10
    }
    transform = transforms.get(config.mode, lambda x: x)
    return [transform(item) for item in data]
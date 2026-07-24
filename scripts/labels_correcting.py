def replace_line_endings(input_file, output_file):
    """
    در انتهای هر خط:
    - اگر 2 باشد، 0 می‌شود
    - اگر 0 باشد، 2 می‌شود
    - اعداد دیگر تغییر نمی‌کنند
    فرمت فایل حفظ می‌شود: نظر      برچسب (۶ فاصله)
    """
    import re

    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    modified_lines = []

    for line in lines:
        stripped_line = line.rstrip('\n')

        if not stripped_line:
            modified_lines.append(line)
            continue

        # پیدا کردن آخرین عدد دنباله‌شده با فاصله/ Tab در خط
        match = re.search(r'[\t ]+([012])\s*$', stripped_line)
        if not match:
            modified_lines.append(line)
            continue

        label = int(match.group(1))
        comment = stripped_line[:match.start()]

        # فقط اگر 2 یا 0 باشد تغییر می‌دهیم
        if label == 2:
            new_label = '0'
        elif label == 0:
            new_label = '2'
        else:
            new_label = str(label)

        # حفظ فرمت: نظر + ۶ فاصله + برچسب
        modified_lines.append(comment + '      ' + new_label + '\n')
    
    # فایل خروجی را می‌نویسیم
    with open(output_file, 'w', encoding='utf-8') as f:
        f.writelines(modified_lines)
    
    print(f"فایل با موفقیت پردازش شد و در {output_file} ذخیره شد.")

# مثال استفاده:
input_file = 'D:\sentiment-analysis\data\sentiment_data.txt'  # فایل ورودی خود را اینجا قرار دهید
output_file = 'D:\sentiment-analysis\data\sentiment_data(3).txt' # فایل خروجی

replace_line_endings(input_file, output_file)